# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import cv2
from collections import deque
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from court_mapping.geometry import (
    CourtHomography, ZONES, LINE_MARGIN, distance_to_boundary,
    fit_homography, project_court_lines,
)
from court_mapping.detector import detect_court_in_video
from court_mapping.visualize import draw_court_overlay
from model2.train_and_track import ShuttleTracker, TRACK_MAX_SPEED, TRACK_MIN_RADIUS
from player_tracker import PlayerTracker


WINNING_SCORE  = 21
WINNING_MARGIN = 2
MAX_SCORE      = 30


class Verdict(str, Enum):
    IN = "IN"; OUT = "OUT"; LET = "LET"; PENDING = "PENDING"


@dataclass
class LandingEvent:
    frame_idx:  int
    pixel_x:    float
    pixel_y:    float
    court_x:    float
    court_y:    float
    confidence: float
    source:     str              # "yolo" | "obb" | "tracknet" | "fused"
    near_line:  bool  = False
    verdict:    Verdict = Verdict.PENDING
    reason:     str   = ""


@dataclass
class PendingVerdict:
    """Tracks the most recent uncertain verdict that may need correction."""
    landing_event: LandingEvent
    frame_idx: int
    is_correctable: bool = True  # Set False after correction or if rally ends clearly
    game_number: int = 1                     # game this verdict belongs to
    hitter_side: Optional[str] = None        # last_hitter_side when the shuttle landed


@dataclass
class MatchState:
    score:            list[int] = field(default_factory=lambda: [0, 0])
    serving_side:     int  = 0
    last_hitter_side: Optional[str] = None   # "LEFT" or "RIGHT"
    side_to_player:   dict = field(default_factory=lambda: {"LEFT": 0, "RIGHT": 1})
    rally_state:      str  = "SERVE_PENDING"  # "SERVE_PENDING" | "RALLY_ACTIVE"
    game:             int  = 1
    history:          list[LandingEvent] = field(default_factory=list)
    pending_verdict:  Optional[PendingVerdict] = None
    last_correction_frame: Optional[int] = None


class CourtCalibrationNeeded(RuntimeError):
    """Raised by auto_calibrate when detection doesn't reach high confidence.

    Carries a still frame and a best-guess corner set so a caller can show a
    manual four-corner correction UI, then recover via apply_manual_corners().
    """
    def __init__(self, median_frame: np.ndarray, corners_guess: np.ndarray,
                 confidence: str, notes: list):
        super().__init__(f"Court detection needs manual correction (confidence={confidence})")
        self.median_frame = median_frame
        self.corners_guess = corners_guess
        self.confidence = confidence
        self.notes = notes


class ScoringEngine:
    """
    Geometric, event-driven rally scorer. The shuttle trajectory itself drives
    a small state machine:

      SERVE_PENDING ──sustained motion──▶ RALLY_ACTIVE ──rally end──▶ point
                                                ▲                        │
                                                └────── cooldown ────────┘

    Hits are sharp direction changes in the trajectory (the court half where
    they happen identifies the hitter). A rally ends when the shuttle comes to
    rest low in the frame, or vanishes while descending near the floor.
    Verdicts are pure homography geometry — no LLM is used or imported.
    """

    # ── Rally start: sustained launch motion ─────────────────────────────────
    _LAUNCH_SPEED  = 8.0   # px/frame
    _LAUNCH_FRAMES = 3     # consecutive fast frames to call the serve

    # ── Hit detection: sharp trajectory direction change ─────────────────────
    _HIT_MIN_SPEED = 6.0                       # px/frame on both legs
    _HIT_MAX_COS   = float(np.cos(np.radians(55)))  # direction change > 55°
    _HIT_GAP_MAX   = 8     # max frame gap between trajectory points
    _HIT_COOLDOWN  = 4     # min frames between two detected hits

    # ── Rally end ─────────────────────────────────────────────────────────────
    _FLOOR_RATIO   = 0.55  # fallback "low in frame" gate when uncalibrated
    _REST_R        = 0.01  # frame heights: detections staying this close = shuttle at rest
    _REST_S        = 0.2   # seconds they must stay there
    _MOTION_S      = 1.0   # the shuttle must have flown within this many seconds before
    _MOTION_D      = 0.1   # ... at least this far (frame heights) from the rest spot
    _GONE_S        = 0.5   # seconds with no detection after a descending low ball
    _FAR_GONE_S    = 1.5   # same, when it was last seen on the far (RIGHT) half
    _ABORT_FRAMES  = 150   # no detections at all → abort rally, no point
    _DESCENDING_THRESHOLD = 1.5  # px/frame, clearly descending velocity (not peak lobs)
    _DESCENT_SPAN  = 16    # frames of track used to judge "descending"
    _REACH_CAP     = 0.5   # frame heights: furthest a pending landing's shuttle can jump
    _TAKEOVER_N    = 3     # ignored detections in a moving chain = the rally is still on
    _TAKEOVER_V    = 0.01  # frame heights per frame (at 30 fps) that chain must move

    # ── After a point: ignore the shuttle being picked up / walked back ──────
    _POINT_COOLDOWN = 75   # frames

    _MAX_PLAUSIBLE_OUT = 2.0  # metres past the line; further = false detection

    def __init__(
            self,
            yolo_weights: Optional[str] = None,
            obb_weights: Optional[str] = None,
            tracknet_weights: Optional[str] = None,
            mode: str = "singles",
            tracking_mode: str = "hybrid",    # passed to ShuttleTracker
            conf_threshold: float = 0.25,
            device: str = "cpu",
            player_model: str = "yolo11n.pt",   # pretrained model for player detection
            player_detection_interval: int = 30, # run player detector every N frames
            detect_stride: int = 1,              # run shuttle inference every Nth frame
            yolo_conf_skip_tracknet: float = 0.65,  # YOLO conf above which TrackNet is skipped
        ):
        self.game_mode = mode
        self.tracking_mode = tracking_mode
        self.conf_threshold = conf_threshold
        self.detect_stride = max(1, detect_stride)
        self.yolo_conf_skip_tracknet = yolo_conf_skip_tracknet
        self.state = MatchState()
        self._zone_poly = ZONES["doubles_back"] if mode == "doubles" else ZONES["singles_back"]

        self.tracker = ShuttleTracker(
            yolo_weights=yolo_weights,
            obb_weights=obb_weights,
            tracknet_weights=tracknet_weights,
            device=device,
        )

        self.court = CourtHomography()
        self._projected_lines = []   # canonical court lines in pixel space, set by auto_calibrate
        self.players = PlayerTracker(model_path=player_model, device=device)
        self._player_detection_interval = player_detection_interval

        self._frame_height: Optional[int] = None
        self.last_shuttle: Optional[tuple] = None  # (x, y, conf, source) for this frame, for visualization
        self._floor_min_y: Optional[float] = None  # pixel y of the far baseline, set by auto_calibrate
        self._traj: deque = deque(maxlen=12)   # (frame_idx, x, y)
        self._prev_court_x: Optional[float] = None
        self._last_det: Optional[tuple] = None  # (frame_idx, x, y, conf, source, vy)
        self._launch_count = 0
        self._rally_dets: list = []    # (frame_idx, x, y) accepted during this rally
        self._landing_cand = None      # (frame_idx, x, y) of a low, descending detection
        self._ignored: list = []       # consecutive detections the reach check ignored
        self._last_hit_frame = -10**9
        self._rally_start_frame = 0
        self._cooldown = 0
        self._batched = False  # precompute_detections owns the tracker frame_buffer

    def auto_calibrate(self, video_path: str, n_frames: int = 90) -> list:
        """
        Auto-detect court corners from the video and calibrate the homography.
        Call this once before starting process_frame().

        Raises CourtCalibrationNeeded (a RuntimeError subclass) instead of
        failing outright when confidence isn't "high" - callers that want a
        manual four-corner fallback can catch it and later call
        apply_manual_corners(); callers that don't care can just catch
        RuntimeError as before.
        """
        # The corner detector always finds the OUTERMOST painted lines, i.e. the
        # doubles boundary, so the homography must be fitted in the doubles
        # frame regardless of game mode. The game mode only selects which zone
        # polygon (self._zone_poly) is used for IN/OUT judgement.
        result = detect_court_in_video(
            video_path=video_path,
            mode="doubles",
            n_frames=n_frames,
            refine=True,
            keep_artifacts=True,
        )
        if not result.success or result.homography is None or result.confidence != "high":
            corners_guess = result.refined_corners
            if corners_guess is None:
                corners_guess = result.rough_corners
            if corners_guess is None:
                h, w = result.median_frame.shape[:2]
                mx, my = w * 0.1, h * 0.1
                corners_guess = np.array([
                    [mx, my], [w - mx, my], [w - mx, h - my], [mx, h - my],
                ], dtype=np.float32)
            raise CourtCalibrationNeeded(
                median_frame=result.median_frame,
                corners_guess=corners_guess,
                confidence=result.confidence,
                notes=result.notes,
            )
        self.court.H = result.homography.H
        self.court.H_inv = result.homography.H_inv
        self._projected_lines = result.projected_lines

        # Pixel y of the far baseline: any floor landing appears at or below
        # this row, so it replaces the crude frame-height floor gate.
        corners = np.array(self._zone_poly, dtype=np.float32).reshape((-1, 1, 2))
        pix = cv2.perspectiveTransform(corners, self.court.H_inv).reshape(-1, 2)
        self._floor_min_y = float(pix[:, 1].min())

        return result.refined_corners.tolist() if result.refined_corners is not None else []

    def apply_manual_corners(self, corners) -> None:
        """
        Calibrate the homography directly from user-supplied corners
        (TL, TR, BR, BL, in pixel space), bypassing HSV segmentation and line
        refinement entirely. Used to recover from a CourtCalibrationNeeded
        manual four-corner fallback.
        """
        pixel_corners = np.array(corners, dtype=np.float32).reshape(4, 2)
        # Same doubles-boundary convention as auto_calibrate: see comment there.
        homo = fit_homography(pixel_corners, mode="doubles")
        if homo is None or homo.H is None:
            raise RuntimeError("Could not fit a homography from the given corners.")
        self.court.H = homo.H
        self.court.H_inv = homo.H_inv
        self._projected_lines = project_court_lines(homo, mode="doubles")

        corners_m = np.array(self._zone_poly, dtype=np.float32).reshape((-1, 1, 2))
        pix = cv2.perspectiveTransform(corners_m, self.court.H_inv).reshape(-1, 2)
        self._floor_min_y = float(pix[:, 1].min())

    def precompute_detections(self, frames: list, first_frame_idx: int) -> dict:
        """
        Batched shuttle detection for a window of consecutive frames.

        Returns {frame_idx: (pos, conf, source)} for the stride frames; pass
        each entry to process_frame(det=...) so the sequential state machine
        consumes them in order without per-frame GPU calls.
        """
        self._batched = True
        if self._cooldown >= len(frames):
            # Whole window sits inside post-point cooldown: no frame will
            # consult a detection, but keep TrackNet context contiguous.
            for f in frames[-3:]:
                self.tracker.frame_buffer.append(f.copy())
            return {}
        stride_pos = [k for k in range(len(frames))
                      if (first_frame_idx + k) % self.detect_stride == 0]
        window_dets = self.tracker.predict_window(
            frames, stride_pos,
            mode=self.tracking_mode,
            conf_threshold=self.conf_threshold,
            yolo_conf_skip_tracknet=self.yolo_conf_skip_tracknet,
            first_frame_idx=first_frame_idx,
            court_H=self.court.H,
        )
        return {first_frame_idx + k: window_dets[k] for k in stride_pos}

    def process_frame(self, frame, frame_idx: int,
                      det: Optional[tuple] = None) -> Optional[LandingEvent]:
        self._frame_height = frame.shape[0]
        self.last_shuttle = None

        # ── Player side mapping (runs every N frames, low overhead) ──────────
        if frame_idx % self._player_detection_interval == 0:
            side_map = self.players.update(frame, self.court)
            if len(side_map) == 2:
                self.state.side_to_player = side_map

        # ── Stride skip: no shuttle inference on non-stride frames ───────────
        # Interpolated positions are visualization-only and never enter _traj,
        # so hit detection still runs between real detections with correct
        # gap normalization.
        if self.detect_stride > 1 and frame_idx % self.detect_stride != 0:
            if self._cooldown > 0:
                self._cooldown -= 1
            if not self._batched:
                self.tracker.frame_buffer.append(frame.copy())
            if len(self._traj) >= 2:
                (t0, x0, y0), (t1, x1, y1) = list(self._traj)[-2:]
                gap = t1 - t0
                if gap > 0 and 0 < frame_idx - t1 <= self._HIT_GAP_MAX:
                    k = frame_idx - t1
                    self.last_shuttle = (x1 + (x1 - x0) / gap * k,
                                         y1 + (y1 - y0) / gap * k,
                                         0.0, "interp")
            return None

        # ── Post-point cooldown: shuttle is being picked up, ignore it ───────
        if self._cooldown > 0:
            self._cooldown -= 1
            return None

        pos, conf, source = det if det is not None else self.tracker.predict_frame(
            frame,
            mode=self.tracking_mode,
            conf_threshold=self.conf_threshold,
            yolo_conf_skip_tracknet=self.yolo_conf_skip_tracknet,
        )

        # ── While a landing is pending, a detection the shuttle couldn't have
        # reached from the previous one is something else, unless a few of
        # them form a moving flight (then the rally is still on) ─────────────
        if (pos is not None and self.state.rally_state == "RALLY_ACTIVE"
                and self._landing_cand is not None and self._last_det is not None):
            lf, lx, ly = self._last_det[:3]
            if np.hypot(pos[0] - lx, pos[1] - ly) > self._reach(frame_idx - lf):
                if not self._ignored_flight(frame_idx, pos):
                    pos, conf, source = None, 0.0, "none"
                else:
                    self._ignored, self._landing_cand = [], None
            else:
                self._ignored = []

        # ── Trajectory bookkeeping ────────────────────────────────────────────
        speed = None
        if pos is not None:
            self.last_shuttle = (pos[0], pos[1], conf, source)
            if self._traj:
                lt, lx, ly = self._traj[-1]
                gap = frame_idx - lt
                if 0 < gap <= self._HIT_GAP_MAX:
                    speed = float(np.hypot(pos[0] - lx, pos[1] - ly)) / gap
            self._traj.append((frame_idx, pos[0], pos[1]))
            self._last_det = (frame_idx, pos[0], pos[1], conf, source,
                              self._descent_speed())

        # ── Net crossing → last hitter is the side the shuttle came FROM ─────
        if pos is not None and self.court.H is not None:
            try:
                court_x, _ = self.court.to_court(pos[0], pos[1])
                if self._prev_court_x is not None:
                    l2r = self._prev_court_x < 0 and court_x > 0
                    r2l = self._prev_court_x > 0 and court_x < 0
                    if l2r or r2l:
                        self.state.last_hitter_side = "LEFT" if l2r else "RIGHT"
                        if self.state.rally_state == "SERVE_PENDING":
                            # Shuttle already over the net — rally is on
                            self._start_rally(frame_idx, announce="net crossing")
                self._prev_court_x = court_x
            except Exception:
                pass

        # ── SERVE_PENDING: rally starts on sustained shuttle motion ──────────
        if self.state.rally_state == "SERVE_PENDING":
            if speed is not None and speed >= self._LAUNCH_SPEED:
                self._launch_count += 1
                if self._launch_count >= self._LAUNCH_FRAMES:
                    self.state.last_hitter_side = self._court_side(pos)
                    self._start_rally(frame_idx, announce=f"launch {speed:.1f}px/f")
                    self._note_rally_det()
            elif pos is not None:
                self._launch_count = 0
            return None

        # ── RALLY_ACTIVE: hit detection ───────────────────────────────────────
        if pos is not None:
            self._detect_hit(frame_idx)

        # ── Rally end A: shuttle came down and rests low in the frame ─────────
        if pos is not None:
            self._note_rally_det()
            spot = self._at_rest()
            if spot is not None:
                return self._finish_rally(frame_idx, spot[0], spot[1], conf, source,
                                          how="came to rest")

        # ── Rally end B: vanished while clearly descending near the floor ────────────
        if pos is None and self._last_det is not None:
            lf, lx, ly, lconf, lsrc, lvy = self._last_det
            if (frame_idx - lf >= self._gone_frames(self._last_det)
                    and self._is_low(ly)
                    and lvy >= self._DESCENDING_THRESHOLD):
                return self._finish_rally(frame_idx, lx, ly, lconf, lsrc,
                                          how="vanished while descending")

        # ── Rally end C: lost the shuttle entirely → abort, no point ─────────
        last_f = self._last_det[0] if self._last_det else self._rally_start_frame
        if frame_idx - last_f > self._ABORT_FRAMES:
            print(f"  ⚠ [{frame_idx}] Rally aborted — shuttle lost for "
                  f"{frame_idx - last_f} frames, no point awarded")
            self._reset_rally()

        return None

    # ------------------------------------------------------------------
    # Rally state machine helpers
    # ------------------------------------------------------------------

    def _is_low(self, py: float) -> bool:
        """True if the pixel row is within the court's floor band."""
        if self._floor_min_y is not None:
            return py >= self._floor_min_y
        return (self._frame_height is not None
                and py > self._FLOOR_RATIO * self._frame_height)

    def _court_side(self, pos) -> Optional[str]:
        if self.court.H is None:
            return None
        try:
            cx, _ = self.court.to_court(pos[0], pos[1])
            return "LEFT" if cx < 0 else "RIGHT"
        except Exception:
            return None

    def _descent_speed(self) -> float:
        """Net downward px/frame over the recent track, not just the last step."""
        last_t, _, last_y = self._traj[-1]
        old = [p for p in self._traj if last_t - p[0] <= self._DESCENT_SPAN]
        t0, _, y0 = old[0]
        return (last_y - y0) / (last_t - t0) if last_t > t0 else 0.0

    def _gone_frames(self, last_det) -> int:
        """Frames to wait for a vanished low, descending shuttle."""
        wait = self._FAR_GONE_S if self._court_side(last_det[1:3]) == "RIGHT" else self._GONE_S
        return max(1, round(wait * self.tracker.fps))

    def _reach(self, dt: int) -> float:
        """Pixels the shuttle can travel in dt frames (same limit as the tracker)."""
        r = TRACK_MIN_RADIUS + TRACK_MAX_SPEED * 30.0 / self.tracker.fps * dt
        return min(r, self._REACH_CAP) * (self._frame_height or 1080)

    def _ignored_flight(self, frame_idx: int, pos) -> bool:
        """Record an ignored detection; True once the ignored ones form a moving flight."""
        h, step = self._frame_height or 1080, 30.0 / self.tracker.fps
        if self._ignored:
            pf, px, py = self._ignored[-1]
            dt = frame_idx - pf
            d = np.hypot(pos[0] - px, pos[1] - py)
            if (dt > self._HIT_GAP_MAX or d > self._reach(dt)
                    or d < self._TAKEOVER_V * h * step * dt):
                self._ignored = []
        self._ignored.append((frame_idx, pos[0], pos[1]))
        return len(self._ignored) >= self._TAKEOVER_N

    def _note_rally_det(self):
        """Add this frame's detection to the rally and update the landing candidate."""
        f, x, y, _, _, vy = self._last_det
        self._rally_dets.append((f, x, y))
        low_desc = self._is_low(y) and vy >= self._DESCENDING_THRESHOLD
        self._landing_cand = (f, x, y) if low_desc else None

    def _at_rest(self):
        """(x, y) where the shuttle has come to rest after real flight, else None.
        Rest means the latest detections stay within _REST_R of their centre for
        _REST_S, low in the frame. Detection jitter breaks a speed test, so the
        spread is used instead."""
        h, fps, d = self._frame_height, self.tracker.fps, self._rally_dets
        best = None
        for k in range(2, len(d) + 1):
            pts = np.array([p[1:] for p in d[-k:]])
            c = pts.mean(axis=0)
            if np.hypot(*(pts - c).T).max() > self._REST_R * h:
                break
            best = (k, c)
        if best is None:
            return None
        k, c = best
        first_f = d[-k][0]
        if d[-1][0] - first_f < self._REST_S * fps or not self._is_low(c[1]):
            return None
        # It must have been flying shortly before (not held in the server's hand)
        moved = [p for p in d[:-k] if first_f - p[0] <= self._MOTION_S * fps
                 and np.hypot(p[1] - c[0], p[2] - c[1]) >= self._MOTION_D * h]
        if len(moved) < 2:
            return None
        # ... and come down into the spot: the top of a high shot also hangs
        # still for a moment, but the shuttle arrives there from below.
        if np.median([p[2] for p in d[:-k][-3:]]) >= c[1]:
            return None
        return float(c[0]), float(c[1])

    def _start_rally(self, frame_idx: int, announce: str):
        # Check if previous verdict needs correction
        if (self.state.pending_verdict is not None
                and self.state.pending_verdict.is_correctable
                and frame_idx - self.state.pending_verdict.frame_idx > 30):  # 30 frames after verdict
            pv = self.state.pending_verdict
            print(f"  ⚠️  Previous verdict may be uncertain | {pv.landing_event.reason} | "
                  f"Call engine.correct_last_verdict(Verdict.IN/OUT) if wrong")

        self.state.rally_state = "RALLY_ACTIVE"
        self._rally_start_frame = frame_idx
        self._launch_count = 0
        print(f"  🏸 [{frame_idx}] Rally active ({announce}) "
              f"hitter={self.state.last_hitter_side or '?'}")

    def _detect_hit(self, frame_idx: int):
        """
        A hit is a sharp direction change between two consecutive trajectory
        legs, both moving at racket speed. The court half where it happens
        identifies the hitter.
        """
        if frame_idx - self._last_hit_frame <= self._HIT_COOLDOWN:
            return
        if len(self._traj) < 3:
            return
        (t0, x0, y0), (t1, x1, y1), (t2, x2, y2) = list(self._traj)[-3:]
        if t1 - t0 > self._HIT_GAP_MAX or t2 - t1 > self._HIT_GAP_MAX:
            return

        v1 = np.array([(x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)])
        v2 = np.array([(x2 - x1) / (t2 - t1), (y2 - y1) / (t2 - t1)])
        s1, s2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if s1 < self._HIT_MIN_SPEED or s2 < self._HIT_MIN_SPEED:
            return
        if float(np.dot(v1, v2)) / (s1 * s2) >= self._HIT_MAX_COS:
            return

        side = self._court_side((x1, y1))
        if side is not None:
            self.state.last_hitter_side = side
            self._last_hit_frame = frame_idx
            print(f"  🏓 [{frame_idx}] Hit by {side} "
                  f"(turn {s1:.0f}→{s2:.0f}px/f)")

    def _finish_rally(self, frame_idx: int, px: float, py: float,
                      conf: float, source: str, how: str) -> Optional[LandingEvent]:
        if self.court.H is None:
            self._reset_rally()
            return None
        try:
            cx, cy = self.court.to_court(px, py)
        except Exception:
            self._reset_rally()
            return None

        event = LandingEvent(
            frame_idx=frame_idx,
            pixel_x=px, pixel_y=py,
            court_x=cx, court_y=cy,
            confidence=conf,
            source=source,
        )

        dist = distance_to_boundary(cx, cy, self._zone_poly)
        event.near_line = abs(dist) < LINE_MARGIN

        # Sanity guard: a real shot lands at most a short distance past the
        # line. Far beyond that = false detection in the crowd/net/background.
        if dist < -(LINE_MARGIN + self._MAX_PLAUSIBLE_OUT):
            event.reason = (f"Discarded — {abs(dist)*100:.0f}cm outside boundary "
                            f"(likely false detection), no point [{how}]")
        elif dist >= 0:
            event.verdict = Verdict.IN
            event.reason = (f"IN: {dist*100:.1f}cm inside "
                            f"[{how}, {source} conf={conf:.2f}]")
        else:
            event.verdict = Verdict.OUT
            event.reason = (f"OUT: {abs(dist)*100:.1f}cm outside "
                            f"[{how}, {source} conf={conf:.2f}]")

        # Mark verdict as potentially correctable if uncertain (near line, low confidence)
        is_uncertain = event.near_line or conf < 0.5

        if event.verdict in (Verdict.IN, Verdict.OUT):
            # Capture before _update_score: a game-deciding point advances
            # state.game and clears last_hitter_side inside _game_over.
            game_number = self.state.game
            hitter_side = self.state.last_hitter_side
            self._update_score(event)
            if is_uncertain:
                # Store this verdict; next service can trigger correction
                self.state.pending_verdict = PendingVerdict(
                    landing_event=event,
                    frame_idx=frame_idx,
                    is_correctable=True,
                    game_number=game_number,
                    hitter_side=hitter_side,
                )
        self.state.history.append(event)
        self._reset_rally()
        self._cooldown = self._POINT_COOLDOWN
        return event

    def _reset_rally(self):
        self.state.rally_state = "SERVE_PENDING"
        self._traj.clear()
        self._prev_court_x = None
        self._last_det = None
        self._launch_count = 0
        self._rally_dets, self._landing_cand, self._ignored = [], None, []

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _update_score(self, event: LandingEvent):
        _opp = {"LEFT": "RIGHT", "RIGHT": "LEFT"}
        landing_side = "LEFT" if event.court_x < 0 else "RIGHT"

        if event.verdict == Verdict.IN:
            # Shuttle landed in-bounds on landing_side's half → other player scored
            scorer_side = _opp[landing_side]
        else:
            # OUT → the player who hit it out loses the point. If we never saw
            # the hitter, the shuttle still fell on landing_side's end of the
            # court, so the hit came from the other side.
            hitter = self.state.last_hitter_side or _opp[landing_side]
            scorer_side = _opp[hitter]

        scorer = self.state.side_to_player[scorer_side]
        self.state.score[scorer] += 1
        print(f"  ✓ Point → {scorer_side} side (Player {scorer + 1}) | "
              f"{event.verdict.value} on {landing_side} | score={self.state.score}")
        self._check_serve_change(scorer)

    def _check_serve_change(self, scorer: int):
        s = self.state.score
        if scorer != self.state.serving_side:
            self.state.serving_side = scorer
        if (s[scorer] >= WINNING_SCORE and s[scorer] - s[1-scorer] >= WINNING_MARGIN) \
                or s[scorer] == MAX_SCORE:
            self._game_over(scorer)

    def _game_over(self, winner: int):
        print(f"Game {self.state.game} won by player {winner + 1}: {self.state.score}")
        self.state.score = [0, 0]
        self.state.game += 1
        self.state.last_hitter_side = None
        self._prev_court_x = None
        # Players switch ends between games; the player tracker re-confirms
        # this from live detections every few frames.
        left_player = self.state.side_to_player["LEFT"]
        right_player = self.state.side_to_player["RIGHT"]
        self.state.side_to_player = {"LEFT": right_player, "RIGHT": left_player}

    def correct_last_verdict(self, new_verdict: Verdict) -> bool:
        """
        Correct the verdict of the most recent uncertain landing.
        Call this when you realize the automated verdict was wrong (e.g., at next service).

        Returns True if correction was applied, False if no correctable verdict exists.
        """
        if self.state.pending_verdict is None or not self.state.pending_verdict.is_correctable:
            return False

        # Corrections cannot cross game boundaries: the score they would
        # adjust was reset when the game ended.
        if self.state.pending_verdict.game_number < self.state.game:
            self.state.pending_verdict.is_correctable = False
            return False

        old_event = self.state.pending_verdict.landing_event
        old_verdict = old_event.verdict

        if old_verdict == new_verdict:
            # No change needed
            self.state.pending_verdict.is_correctable = False
            return False

        # Use the hitter recorded at landing time — last_hitter_side may
        # already belong to the next rally when the correction arrives.
        hitter_side = self.state.pending_verdict.hitter_side

        # Reverse the old point
        old_scorer_side = self._verdict_to_scorer_side(old_event, old_verdict, hitter_side)
        old_scorer = self.state.side_to_player[old_scorer_side]
        self.state.score[old_scorer] -= 1

        # Award the new point
        new_scorer_side = self._verdict_to_scorer_side(old_event, new_verdict, hitter_side)
        new_scorer = self.state.side_to_player[new_scorer_side]
        self.state.score[new_scorer] += 1

        # Update the event record
        old_event.verdict = new_verdict
        old_event.reason = f"CORRECTED to {new_verdict.value}: {old_event.reason}"

        self.state.pending_verdict.is_correctable = False
        self.state.last_correction_frame = self._rally_start_frame

        print(f"  🔄 Verdict corrected: {old_verdict.value} → {new_verdict.value} | "
              f"score={self.state.score}")
        return True

    def _verdict_to_scorer_side(self, event: LandingEvent, verdict: Verdict,
                                hitter_side: Optional[str] = None) -> str:
        """
        Helper to determine which side scored based on landing location and verdict.
        Mirrors logic from _update_score().
        """
        _opp = {"LEFT": "RIGHT", "RIGHT": "LEFT"}
        landing_side = "LEFT" if event.court_x < 0 else "RIGHT"

        if verdict == Verdict.IN:
            return _opp[landing_side]
        else:  # OUT
            hitter = hitter_side or self.state.last_hitter_side or _opp[landing_side]
            return _opp[hitter]

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw_court_boundaries(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw the detected court grid onto the frame and return the annotated
        copy. Uses the canonical lines projected by court_mapping during
        auto_calibrate(); returns the frame unchanged if not calibrated.
        """
        if not self._projected_lines:
            return frame
        return draw_court_overlay(frame, self._projected_lines, corners=None)
