from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class RefinementDebug:
    """Optional intermediate artefacts for debug visualisation."""
    white_mask: Optional[np.ndarray]                          # white pixels inside search region
    component_mask: Optional[np.ndarray]                      # per-side candidate points actually fitted, rendered as a mask
    boundary_points: List[np.ndarray]                         # candidate points fitted per side (top, right, bottom, left)
    fitted_lines: List[Optional[Tuple[float, float, float]]]  # (a,b,c) per side
    side_was_refined: List[bool]                              # per side, True if the robust fit succeeded


@dataclass
class RefinementResult:
    refined_corners: np.ndarray                  # (4, 2) float32
    # Per-CORNER mask (TL, TR, BR, BL): True iff both adjacent sides were refined
    # by robust line fitting (not just the rough-quad fallback).
    used_refinement_mask: List[bool]
    debug: Optional[RefinementDebug] = None


# Side ordering: TL→TR (top), TR→BR (right), BR→BL (bottom), BL→TL (left)
_SIDES = [(0, 1), (1, 2), (2, 3), (3, 0)]


def refine_corners(
    image: np.ndarray,
    rough_corners: np.ndarray,
    surface_mask: Optional[np.ndarray] = None,
    court_hue: Optional[float] = None,
    v_min: int = 160,
    s_max: int = 70,
    debug: bool = False,
) -> RefinementResult:
    """
    Refine the rough court corners by fitting lines to the court line grid.

    The painted court lines contrast sharply with the court surface. For each
    of the 4 sides, only pixels within a band near that side's OWN rough-quad
    edge are considered as candidates for it. Within that band, the extreme
    pixels (topmost/bottommost per column for the top/bottom sides, leftmost/
    rightmost per row for the left/right sides) trace the OUTER edge of the
    doubles boundary line, which is the official court boundary. Each side is
    fitted independently with a robust RANSAC line through its own candidate
    points, and adjacent lines are intersected to obtain the corners.

    Restricting each side to a band near its own rough edge, instead of
    pooling extreme pixels across the whole court region, matters for two
    reasons: it stops a sparse or partial line grid from having its near and
    far (or left and right) sides confused with each other, since a side's
    search band structurally cannot see pixels belonging to the opposite
    side; and it rejects saturated clutter (crowd, signage) that happens to
    lie somewhere inside the court region but isn't actually near any of the
    4 sides. The rough quad from HSV surface segmentation already gives a
    positional prior for roughly where each side is, even before any line
    detection runs, so there's no need to guess this from the line pixels
    alone.

    This avoids the failure mode of segment/corridor search around the rough
    quad: the HSV surface mask bleeds onto the green apron and sponsor-banner
    strip, so the rough sides can sit far from the true lines and corridor
    search then locks onto white banner text instead of the baseline.

    `surface_mask` should be the HSV court-surface mask. If omitted, the
    filled rough quadrilateral is used as the search region instead.

    `court_hue` is the surface's sampled hue (`SegmentationResult.sampled_hue`).
    When given, each side first tries pixels painted in a saturated colour
    that contrasts with the surface (e.g. yellow lines on a blue court),
    falling back per-side to the white/desaturated detector below when the
    colour-contrast path doesn't find enough qualifying points for that
    particular side (rather than an all-or-nothing choice for the whole
    quad).
    """
    h, w = image.shape[:2]

    if surface_mask is not None:
        region = surface_mask
    else:
        region = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(region, [rough_corners.astype(np.int32)], 255)
    # Dilate so the white lines on the region border are fully included.
    region = cv2.dilate(region, np.ones((31, 31), np.uint8))

    # ── 1. candidate line-pixel masks, restricted to the court region ──────
    hsv = None
    if image.ndim == 2:
        white = cv2.inRange(image, v_min, 255)
    else:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, v_min), (180, s_max, 255))
    white = cv2.bitwise_and(white, region)
    white_ys, white_xs = np.nonzero(white)

    colored_ys = colored_xs = None
    if court_hue is not None and hsv is not None:
        # Lines are painted to contrast with the court surface, so "saturated
        # colour far from the surface hue" is a much less ambiguous line
        # signal than "bright and desaturated" (a reflective floor/wall seam
        # can satisfy that just as well as white paint) — and it's the only
        # signal at all when lines are a saturated colour like yellow.
        hue = hsv[:, :, 0].astype(np.int16)
        hue_diff = np.minimum(np.abs(hue - int(court_hue)), 180 - np.abs(hue - int(court_hue)))
        colored = ((hsv[:, :, 2] > 100) & (hsv[:, :, 1] > 65) & (hue_diff > 30)).astype(np.uint8) * 255
        colored = cv2.bitwise_and(colored, region)
        colored_ys, colored_xs = np.nonzero(colored)

    rough_w = float(rough_corners[:, 0].max() - rough_corners[:, 0].min())
    rough_h = float(rough_corners[:, 1].max() - rough_corners[:, 1].min())
    # How far a pixel may sit from its own side's rough edge and still count
    # as a candidate for that side: wide enough to absorb rough-quad slack,
    # far narrower than the near/far or left/right separation of a real court.
    band_v = float(np.clip(0.15 * rough_h, 40.0, 150.0))
    band_h = float(np.clip(0.15 * rough_w, 40.0, 150.0))
    angle_priors = [(0.0, 20.0), (90.0, 45.0), (0.0, 20.0), (90.0, 45.0)]

    # ── 2. per-side candidate points & robust line fit ──────────────────────
    # Each side only looks at pixels near its OWN rough edge, trying the
    # colour-contrast mask first and falling back to white within that same
    # band when colour doesn't have enough qualifying points for this side.
    fitted: List[Optional[Tuple[float, float, float]]] = [None, None, None, None]
    boundary_points: List[np.ndarray] = [np.empty((0, 2)) for _ in range(4)]
    for side_idx, (i, j) in enumerate(_SIDES):
        rough_line = _line_through_two_points(rough_corners[i], rough_corners[j])
        band = band_v if side_idx in (0, 2) else band_h
        expected_angle, angle_tol = angle_priors[side_idx]

        for xs_all, ys_all in ((colored_xs, colored_ys), (white_xs, white_ys)):
            if xs_all is None or len(xs_all) == 0:
                continue
            near = _perp_distance(xs_all, ys_all, rough_line) <= band
            if not np.any(near):
                continue
            xs_b, ys_b = xs_all[near], ys_all[near]
            if side_idx == 0:
                cand, _ = _column_extremes(xs_b, ys_b)   # far baseline: outer = topmost
            elif side_idx == 2:
                _, cand = _column_extremes(xs_b, ys_b)   # near baseline: outer = bottommost
            elif side_idx == 1:
                _, cand = _row_extremes(xs_b, ys_b)       # right sideline: outer = rightmost
            else:
                cand, _ = _row_extremes(xs_b, ys_b)       # left sideline: outer = leftmost
            line = _fit_line_to_points(cand, expected_angle_deg=expected_angle, angle_tol_deg=angle_tol)
            if line is not None:
                fitted[side_idx] = line
                boundary_points[side_idx] = cand
                break  # colour path satisfied this side; don't fall back to white

    side_was_refined = [ln is not None for ln in fitted]
    for side_idx, (i, j) in enumerate(_SIDES):
        if fitted[side_idx] is None:
            fitted[side_idx] = _line_through_two_points(rough_corners[i], rough_corners[j])

    # ── 3. intersect adjacent lines → corners ────────────────────────────
    # Side order: top (0), right (1), bottom (2), left (3).
    # Corner k is the intersection of side[(k-1)%4] and side[k]:
    #   k=0 (TL): left ∩ top, k=1 (TR): top ∩ right,
    #   k=2 (BR): right ∩ bottom, k=3 (BL): bottom ∩ left
    refined_pts: List[Optional[np.ndarray]] = []
    used: List[bool] = []
    for k in range(4):
        prev_idx = (k - 1) % 4
        pt = _intersect_lines(fitted[prev_idx], fitted[k])
        refined_pts.append(pt)
        used.append(
            pt is not None
            and side_was_refined[prev_idx]
            and side_was_refined[k]
        )

    final = np.array([
        refined_pts[i] if refined_pts[i] is not None else rough_corners[i]
        for i in range(4)
    ], dtype=np.float32)

    debug_info = None
    if debug:
        debug_component = np.zeros((h, w), dtype=np.uint8)
        for pts in boundary_points:
            if len(pts):
                px = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
                py = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)
                debug_component[py, px] = 255
        debug_info = RefinementDebug(
            white_mask=white,
            component_mask=debug_component,
            boundary_points=boundary_points,
            fitted_lines=list(fitted),
            side_was_refined=side_was_refined,
        )

    return RefinementResult(
        refined_corners=final,
        used_refinement_mask=used,
        debug=debug_info,
    )


# ─── Boundary point extraction ──────────────────────────────────────────────

def _column_extremes(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Topmost and bottommost component pixel per column, as (x, y) arrays."""
    order = np.lexsort((ys, xs))
    x_s, y_s = xs[order], ys[order]
    ux, start = np.unique(x_s, return_index=True)
    end = np.r_[start[1:], len(x_s)] - 1
    top = np.column_stack([ux, y_s[start]]).astype(np.float64)
    bottom = np.column_stack([ux, y_s[end]]).astype(np.float64)
    return top, bottom


def _row_extremes(xs: np.ndarray, ys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Leftmost and rightmost component pixel per row, as (x, y) arrays."""
    order = np.lexsort((xs, ys))
    x_s, y_s = xs[order], ys[order]
    uy, start = np.unique(y_s, return_index=True)
    end = np.r_[start[1:], len(y_s)] - 1
    left = np.column_stack([x_s[start], uy]).astype(np.float64)
    right = np.column_stack([x_s[end], uy]).astype(np.float64)
    return left, right


# ─── Line fitting & intersection ────────────────────────────────────────────

def _fit_line_to_points(
    points: np.ndarray,
    expected_angle_deg: float,
    angle_tol_deg: float,
    iterations: int = 400,
    inlier_threshold_px: float = 2.0,
    min_inliers: int = 30,
) -> Optional[Tuple[float, float, float]]:
    """
    RANSAC line fit through boundary points with an angle prior, refined by
    total least squares on the inliers. Returns implicit (a, b, c) with
    a*x + b*y + c = 0, or None when no acceptable line is found.
    """
    P = np.asarray(points, dtype=np.float64)
    if len(P) < min_inliers:
        return None

    rng = np.random.default_rng(seed=42)
    best: Optional[Tuple[float, float, float]] = None
    best_n = 0
    expected = expected_angle_deg % 180.0

    for _ in range(iterations):
        i, j = rng.integers(0, len(P), size=2)
        d = P[j] - P[i]
        span = float(np.hypot(d[0], d[1]))
        if span < 20.0:
            continue
        angle = float(np.degrees(np.arctan2(d[1], d[0]))) % 180.0
        diff = abs(angle - expected)
        if min(diff, 180.0 - diff) > angle_tol_deg:
            continue
        a, b = d[1] / span, -d[0] / span
        c = -(a * P[i, 0] + b * P[i, 1])
        dist = np.abs(P[:, 0] * a + P[:, 1] * b + c)
        n = int((dist <= inlier_threshold_px).sum())
        if n > best_n:
            best_n, best = n, (a, b, c)

    if best is None or best_n < min_inliers:
        return None

    # Total-least-squares refit on the inliers.
    a, b, c = best
    dist = np.abs(P[:, 0] * a + P[:, 1] * b + c)
    inliers = P[dist <= inlier_threshold_px]
    centroid = inliers.mean(axis=0)
    _, _, vt = np.linalg.svd(inliers - centroid, full_matrices=False)
    direction = vt[0]
    a, b = float(direction[1]), float(-direction[0])
    c = float(-(a * centroid[0] + b * centroid[1]))
    return (a, b, c)


def _line_through_two_points(
    p1: np.ndarray, p2: np.ndarray
) -> Tuple[float, float, float]:
    """Return implicit line (a, b, c) such that a*x + b*y + c = 0."""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    a = y2 - y1
    b = x1 - x2
    c = -(a * x1 + b * y1)
    return (a, b, c)


def _perp_distance(
    xs: np.ndarray, ys: np.ndarray, line: Tuple[float, float, float]
) -> np.ndarray:
    """Perpendicular distance from each (x, y) to implicit line (a, b, c)."""
    a, b, c = line
    norm = float(np.hypot(a, b))
    if norm < 1e-9:
        return np.full(xs.shape, np.inf)
    return np.abs(a * xs + b * ys + c) / norm


def _intersect_lines(
    line1: Optional[Tuple[float, float, float]],
    line2: Optional[Tuple[float, float, float]],
) -> Optional[np.ndarray]:
    if line1 is None or line2 is None:
        return None
    a1, b1, c1 = line1
    a2, b2, c2 = line2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-9:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (a2 * c1 - a1 * c2) / det
    return np.array([x, y], dtype=np.float32)
