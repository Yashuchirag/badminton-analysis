# Backend Scoring Analysis

Investigation into the report that the scoring mechanism "did not work correctly at all" on a
real video. Scope: the full pipeline from court auto-calibration through shuttle tracking to the
IN/OUT scoring state machine. Nothing under `backend/model2/` was modified; its videos and
trained weights were used as read-only test input.

## Headline finding

The scoring engine does not crash on real-world footage. It silently calibrates the court
**wrong** and then keeps running as if nothing were amiss. Running the full production
`ScoringEngine` (the same class and weights used by `integrated_main.py`) against
`backend/video/Match_Video.mp4` for 1800 frames (30.5 seconds of real rally play) produced:

- `calibration_error: null` (no exception was raised)
- `frames_processed: 1800`
- `final_score: [0, 0]`
- `landings: []` (zero IN/OUT verdicts of any kind)

Thirty seconds of continuous play, including visible rallies with real shots landing on the
court, produced not one scoring event. That matches the "did not work correctly at all" report
exactly. See `sample_run_log.json` and `court_mapping_sample.mp4` in this folder.

The direct cause is visible in `court_screenshot.png`: the green court-boundary overlay, drawn
by the real `ScoringEngine.draw_court_boundaries()` using the homography it calibrated at
startup, is a thin horizontal band sitting in the middle of the frame, cutting across a walkway,
a trash can, and gym chairs, roughly halfway between the near court and the far courts. It has
no relationship to the actual court lines, which are the large blue court filling the entire
foreground. Because every landing check is done in this wrong court's coordinate space, real
shuttle landings on the real court are being evaluated against geometry that describes empty
walkway space instead, so they never register as IN or OUT.

## Why calibration fails silently: two compounding root causes

### Root cause 1: HSV court segmentation breaks down on real venues

`court_mapping/segment.py` (`segment_court_hsv`) finds the court by sampling a fixed patch of
the frame and building an HSV color mask around that sample, then `court_mapping/geometry.py`
(`mask_to_quadrilateral`) fits a quadrilateral to the largest resulting blob. This works only
when:

1. exactly one court is visible, and its floor color is unique in the frame, and
2. the camera is static, since `court_mapping/temporal.py`'s `compute_median_frame()` builds a
   single median frame across `n_frames` samples and assumes the scene doesn't move underneath it.

Real venues violate both assumptions. `backend/video/Match_Video.mp4` and most of the dataset
videos in `backend/model2/dataset/videos/` are filmed at multi-court facilities where every
court shares the same floor color. The HSV mask in `calibration_survey/match_video_mask.png`
shows this directly: it's a single large white blob spanning almost the full frame width,
merging the near court and the background courts into one region because they're all the same
blue. `mask_to_quadrilateral` then fits a quad to a stepped plateau near the middle of that blob
rather than the true near-court boundary at the bottom of the frame, which is exactly the wrong
region seen in `court_screenshot.png`.

To measure how often this happens, I ran `detect_court_in_video()` (the same function
`auto_calibrate` calls) against five videos: the app's bundled match video and four videos from
`backend/model2/dataset/videos/`. Stills and masks for all five are saved in
`calibration_survey/`.

| Video | success | confidence | Mask coverage | Notes |
|---|---|---|---|---|
| `video/Match_Video.mp4` | True | **medium** | 41.4% | Refinement used on 2/4 corners. Overlay lands on background walkway, not the court (see screenshot). |
| `model2/dataset/videos/Sample_1.mp4` | True | **low** | 58.3% | Refinement used on 0/4 corners. |
| `model2/dataset/videos/Sample_5.mp4` | True | **low** | 50.1% | Refinement used on 0/4 corners. Overlay corners land on a bystander sitting by the net post; lines cross multiple courts and people. |
| `model2/dataset/videos/20260215_155958.mp4` | True | **low** | 28.3% | Refinement used on 0/4 corners. |
| `model2/dataset/videos/Badminton_Training_Video.mp4` | True | **low** | 58.4% | Refinement used on 0/4 corners. Median frame itself shows motion-blur ghosting (duplicated railings and a duplicated person), meaning the source camera was moving, which breaks the static-camera assumption independently of the color problem. |

Every single one of the five reports `success: True`. None raised an exception. Visual
inspection of the overlays (`calibration_survey/*_still.png`) shows that at best one of the five
(`match_video`, "medium") is even close to plausible, and it is still visibly wrong; the other
four are not just imprecise but land on unrelated parts of the scene entirely (bystanders,
walkways, net posts). "Low confidence" in this codebase means the calibration is essentially
garbage, not merely imprecise, and "success: True" carries no guarantee that the quadrilateral
corresponds to a real court at all.

### Root cause 2: the confidence score is computed but never checked

This is the more important finding, because it explains why root cause 1 is allowed to reach
production instead of being caught.

`court_mapping/detector.py` computes a real confidence classification for every calibration:

```python
def _classify_confidence(n_refined: int, validation_ok: bool, area_ratio: float) -> str:
    if not validation_ok:
        return "low"
    if n_refined >= 3 and area_ratio >= 0.10:
        return "high"
    if n_refined >= 2 and area_ratio >= 0.07:
        return "medium"
    return "low"
```
(`court_mapping/detector.py:154-161`)

`success`, by contrast, is set to `final_report.ok` (`detector.py:139`), the output of
`validate_corners()`, which is a purely geometric sanity check: are the four points in-bounds,
convex, non-degenerate, and above a minimum area ratio. It says nothing about whether the
quadrilateral is actually sitting on painted court lines. A quadrilateral spanning the wrong
court, or a chunk of walkway, easily passes this check, which is exactly what happened here.

The bug is that `ScoringEngine.auto_calibrate()` only ever gates on `success`:

```python
result = detect_court_in_video(
    video_path=video_path,
    mode="doubles",
    n_frames=n_frames,
    refine=True,
    keep_artifacts=debug,
)
if not result.success or result.homography is None:
    raise RuntimeError(
        f"Court detection failed (confidence={result.confidence}). "
        f"Notes: {result.notes}"
    )
self.court.H = result.homography.H
```
(`backend/llm/scoring_engine.py:160-172`)

The error message even interpolates `confidence` into the text, which only makes sense if
confidence was meant to matter, but the `if` above it never inspects `result.confidence`. A
"low" confidence result is accepted into `self.court.H` exactly the same way a "high" confidence
one would be. This is not limited to the current code path either: the previously-existing
manual diagnostic script `scripts/check_court.py` (deleted from the working tree, recoverable
via `git show HEAD:scripts/check_court.py`) has the identical gap, printing confidence for a
human to read but branching only on `success`. The same oversight exists in both a current
production path and an older manual tool, which suggests it's a structural gap in how the two
fields are threaded through the codebase rather than a one-off mistake in a single call site.

## Compounding failure: PlayerTracker inherits the bad calibration

`backend/llm/player_tracker.py`'s `PlayerTracker.update()` has a safety check at line 89:

```python
if court.H is None:
    return {}
```

This looks like it should prevent player-side tracking from running on an uncalibrated court,
and it would, if calibration failure ever left `court.H` as `None`. But per root cause 2 above,
a failed-but-"successful" calibration always populates `court.H` with something, just the wrong
homography. `PlayerTracker` has no way to know the homography is wrong, so it proceeds to bucket
players into LEFT/RIGHT court halves using `court.to_court()` (line 165) against geometry that
doesn't describe the real court. The one short-circuit that exists in the codebase for "court
isn't ready" doesn't cover the failure mode that actually occurs.

## Secondary finding: inconsistent `n_frames` across call sites

The same calibration routine is invoked with three different sample sizes depending on entry
point:

- `scripts/check_court.py` (deleted, recoverable from git history): `n_frames=40`
- `backend/session.py` (`_process_chunk`, the production upload/live path): `n_frames=60`
- `backend/llm/scoring_engine.py` (`auto_calibrate` default, used implicitly by
  `integrated_main.py` since it passes no argument): `n_frames=90`

Since calibration quality depends on how many frames go into the temporal median, the same
footage can calibrate differently, and land in a different confidence bucket, purely depending
on which script or endpoint processes it. This didn't cause the specific failure reproduced
here, but it's worth unifying since it makes bugs like this harder to reproduce consistently
across manual testing and the real backend.

## What isn't implicated

The geometric rally state machine (`SERVE_PENDING` / `RALLY_ACTIVE`) and the shuttle detector
itself were not shown to be at fault here. In `court_screenshot.png` the OBB detector correctly
picks up the shuttle in flight with 0.84 confidence. The chain from "shuttle position" to
"IN/OUT verdict" was simply never exercised meaningfully in this run, because it depends
entirely on the court coordinate transform (`court.to_court()`), and that transform was wrong
from the first frame onward. Everything downstream of calibration is working on bad input, not
malfunctioning on its own.

## Improvement suggestions

1. **Gate on confidence, not just success.** In `ScoringEngine.auto_calibrate()` (and anywhere
   else that calls `detect_court_in_video`), treat `confidence in ("low", "failed")` as a hard
   failure the same way a missing homography is treated today. This alone would have turned
   this session's `Match_Video.mp4` run into a clear, catchable error instead of a silent
   walkway-shaped court.
2. **Make `validate_corners()` plausibility-aware, not just geometrically sane.** A minimum area
   ratio and convexity check will happily pass a quadrilateral drawn on a walkway. Consider also
   checking aspect ratio against the expected badminton court ratio (13.4:6.1 doubles) after
   perspective correction, and rejecting quads whose long axis is near-horizontal and sits far
   from the bottom of the frame, which is the pattern seen in the `match_video` and
   `training_4k` failures here.
3. **Don't rely on pure color segmentation in multi-court scenes.** Since the nearest court to
   the camera is what the system actually wants, biasing `segment_court_hsv`/
   `mask_to_quadrilateral` toward the blob closest to the bottom-center of the frame (rather than
   simply the largest blob) would resolve the specific multi-court failure seen in all five
   surveyed videos.
4. **Add a manual four-corner fallback.** When confidence comes back low, let the app prompt the
   user to tap the four court corners once instead of silently proceeding. This is a much
   smaller change than fixing segmentation robustly and gives a reliable escape hatch.
5. **Make `PlayerTracker` confidence-aware.** Its existing `court.H is None` short-circuit
   doesn't protect against a wrong-but-present homography. It should also short-circuit (or the
   engine should not call it at all) when the calibration that produced `court.H` was below the
   confidence threshold from suggestion 1.
6. **Unify `n_frames` into one named constant** shared by `auto_calibrate`, `session.py`, and any
   future diagnostic scripts, so the same video always calibrates the same way regardless of
   entry point.
7. **Surface calibration confidence to the frontend before committing GPU time.** Calibration
   currently takes a full temporal median plus segmentation pass before any shuttle/player
   inference starts. Returning confidence at that point (already computed, just not surfaced)
   lets the app warn the user or ask them to reposition the camera before spending minutes on
   full-video processing that can't produce a working scoreboard.

## Artifacts in this folder

- `court_mapping_sample.mp4`: the full `ScoringEngine` pipeline run against
  `video/Match_Video.mp4` for 1800 frames (H.264, 1920x1080, ~30.5s), with the live court overlay,
  shuttle marker, scoreboard, and rally-state readout drawn exactly as the production code draws
  them.
- `court_screenshot.png`: frame 90 of that run, showing the miscalibrated court overlay described
  above.
- `sample_run_log.json`: calibration error (none raised), frame count, final score, and the full
  landing-event list (empty) from that run.
- `calibration_survey/`: the five-video survey referenced in the results table above, including
  `summary.json` (raw notes/confidence per video) and a `_still.png` + `_mask.png` pair per video.

All testing used videos already present in the repository (`video/Match_Video.mp4` and files
under `model2/dataset/videos/`, used read-only) and trained weights already present under
`model2/models/`. Nothing under `backend/model2/` was created, modified, or deleted.
