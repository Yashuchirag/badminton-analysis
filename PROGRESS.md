# PROGRESS

## 1. Next action

T11 is merged: the v2 scoring rules now live in `backend/llm/scoring_engine.py`
(user approved the v2 videos). Replay with the app engine gives phone 3 of 7
right and broadcast 11 of 11 right, no false points, same point times as v2.
Further gains need better detection (raised camera or TrackNet fine-tuning),
since TrackNet never sees 4 of the 7 phone landings.
Backend runs TrackNet only (T5). YOLO retraining is on hold.

## 2. Context

- Trained weights live in `backend/model2/models/claudette_trained/`. They were trained
  on a separate machine ("claudette") that is no longer accessible, so these files are
  the only copy and no training logs survive.
- Deployed: `yolo_obb_finetune/weights/best.pt` and `tracknetv2/tracknetv2_best.pth`
  (epoch 2 of the first run). `yolo_finetune` exists but is not loaded.
- Any retraining runs locally on the RTX 2060 (6 GB VRAM, ~5 GB RAM in WSL).

## 3. Done

- **T1 [DONE]** TrackNet input size check. `tracknetv2_best.pth` was trained at
  **256**. Inference (`TRACKNET_SIZE = 256`) already matches; the `512` in
  `shuttle_config.json` is stale. Results in section 8.

- **T2 [DONE]** YOLO-OBB inference size check. The deployed path squashes frames to
  416 and Ultralytics then upscales them to its default imgsz 640, so it loses
  detail without saving compute. Passing the native frame (letterbox 640, as in
  training) is much better on own footage and about even on public footage.
  Not yet applied to code. Results in section 8.

- **T3 [DONE]** Side-by-side tracking videos via
  `backend/model_comparision/compare_tracking.py` (temporary, uncommitted). Outputs
  `Match_Video_yolo.mp4` / `Match_Video_tracknet.mp4` + CSVs in the same folder.
  Key result: YOLO-OBB is locked onto a static background light for 98% of the
  video. Results in section 8.

- **T5 [DONE]** Backend switched to TrackNet-only shuttle detection (user decision,
  2026-12-01): `backend/main.py` sets `OBB_WEIGHTS = None` and
  `tracking_mode = "tracknet"`. Verified: engine built from `_engine_kwargs` loads
  no YOLO model, all detections on 96 Match_Video frames have source `tracknet`;
  `llm/test_scoring_corrections.py` 6/6 pass. `llm/scoring_main.py` and
  `llm/integrated_main.py` still load YOLO-OBB (standalone scripts, untouched).

## 4. In progress

- **T6 [DONE]** Results: broadcast 8 points over
  11 rally clips (final 6-2), two of them suspicious ("came to rest ~190 cm inside"
  within the first second of a clip: frames 20 and 2522); clips 1_09_06,
  2_02_07, 2_03_08 got no point. Match_Video: 0 points; one rally started at frame
  22 and never ended, with 309 "hits" at up to 405 px/frame because TrackNet keeps
  switching to shuttles on other courts (rally never goes still, lost, or low).
  Scored videos for manual verification.
  User check: broadcast scored mostly accurately, but at least one landing was
  missed and only credited later while the next server held the shuttle (clip 6:
  detections jumped 150 to 294 px/frame near the clip end, so no rally-end rule
  fired; after the cut the still shuttle in the server's hand triggered "came to
  rest"). Phone footage: no scoring at all. Trail "random lines": partly an overlay
  bug in score_video.py (trail never expires old points, so it links positions
  across gaps), partly real TrackNet jumps.
  `backend/model_comparision/score_video.py` (temporary) runs the app's scoring
  pipeline (engine from `main._engine_kwargs`, session-style 32-frame windows) and
  writes `<stem>_scored.mp4`, `<stem>_scored_events.csv`, `<stem>_scoring_log.txt`.
  Auto calibration reported "high" on both videos but was wrong (Match_Video: flat
  rectangle; broadcast: traced the green surround). Manual corners measured from
  zoomed line intersections, validated against net posts:
  - Match_Video: `[[758.2,644.4],[1132.3,645.0],[2176.6,1208.7],[-364.3,1204.3]]`
  - Broadcast_Test_match1: `[[391.9,255.4],[910.9,285.7],[817.6,716.6],[46.3,660.4]]`

- **T7 [DONE]** Clean TrackNet positions before scoring (user go-ahead 2026-12-01):
  keep every heatmap peak instead of the single argmax, pick the peak that
  continues the current track (rejecting impossible jumps), drop peaks outside the
  court volume (floor outside the lines, too high), and fix the score_video.py
  trail. Verify: broadcast accuracy vs ground truth not worse, both scored videos
  rerun with the saved corners, Match_Video gets points, scoring tests pass.
  Code: `model2/train_and_track.py` (`_heatmap_peaks`, `_main_court_test`,
  `_pick_on_track`, used by `predict_window`), `llm/scoring_engine.py` passes frame
  index and court homography, `session.py` passes fps. Verified: tests 6/6;
  broadcast 10 points over 11 rallies (was 8); Match_Video 3 points (was 0).
  Results in section 8. User check: broadcast scoring accurate; phone footage
  better than before but still not accurate.

- **T8 [DONE]** Deleted `backend/model_comparision/` on request (comparison and
  scoring scripts, all test videos, CSVs, logs). Every path into that folder in
  this file is now historical. The manual corners above are the only
  values worth keeping from it.

- **T9 [DONE]** Root README updated for TrackNet-only tracking, the track
  filtering, the phone-footage and calibration known issues, and a pointer to
  this file. Committed with the T5/T7 code.

- **T10 [DONE]** `backend/README.md` updated: pipeline step 2 describes
  TrackNet-only tracking and the track filtering, setup names the deployed
  weights, and the CLI example uses `--mode tracknet` (noting that the `track`
  action doesn't apply the filtering). Branch `tracknet-only-tracking` merged
  into `main` and pushed to origin (2026-12-01).

- **T11 [DONE, merged into llm/scoring_engine.py 2026-12-01]** Improve phone-footage scoring
  (Match_Video.mp4). Work lives in `backend/phone_scoring/` (user's choice: a test
  folder like model_comparision, merged into the app by hand later):
  - `ground_truth.csv`: 7 rallies read from cropped contact sheets.
    `broadcast_ground_truth.csv` (from `make_broadcast_gt.py`): 11 rallies, landing =
    last visible shuttle in each dataset clip.
  - `cache_dets.py` caches every candidate peak per stride frame; `replay.py`
    redoes the track pick and replays the engine in seconds. Verified faithful:
    replay matches `score_video.py` (real pipeline) exactly on both videos.
  - `engine_exp.py`: `ExpScoringEngine` with fix1 (descent over the last 16
    frames, not the last step), fix2 (detections unreachable from a pending
    landing are ignored), fix3 (the "vanished" wait is 0.33 s, not 10 frames).
  - `Broadcast_Test_match1.mp4` rebuilt from the dataset clips. Its re-encode
    changed 4 of the 10 T7 broadcast calls, so the rules are fragile.
  The detector never sees 4 of the 7 phone landings (R1, R4, R6, R7 have no peak
  near the landing at all), so rules can reach at most ~3/7. User chose rule work
  only (option 3), verified on phone footage only. Final rules: fix1, fix2 with a
  reach cap of 0.5 frame heights (fix5), wait 0.5 s, far-half wait 1.5 s (fix4).
  Result 3/7 right, 0 false points (app: 2/7, 1 false). The real pipeline run
  matches the replay exactly. Scored video:
  regenerate with `phone_scoring/score_video.py --video-out`. The v2 rules were
  merged into `llm/scoring_engine.py`. `phone_scoring/` is now local only (git
  ignored, untracked at the user's request) and keeps just score_video.py,
  replay.py, cache_dets.py, the two detection caches and the two ground truths;
  engine_exp.py, trace.py and make_broadcast_gt.py were deleted.

## 5. Backlog (from the 2026-11-30 context review)

- **Court auto calibration reports "high" confidence while wrong** on both
  Match_Video and the broadcast test match (T6). The app would then score against
  the wrong court with no manual-corner prompt.
- **Top priority (T3):** on `Match_Video.mp4`, YOLO-OBB reports a box on 100% of
  frames, 98.4% of them on one static light/reflector on a background pole near
  pixel (515, 408), at conf ~0.82. Because conf >= 0.65 skips TrackNet, the
  production hybrid mode effectively tracks that light for the whole video. Fix
  options: reject static detections (median-frame / frame-difference check),
  consider non-top boxes, crop to the court, and add hard negatives from own venue.

- YOLO-OBB often fires confidently on the wrong object: on public test frames it
  detects on 84 to 91% of shuttle frames but only ~59% land within 20 px, and it
  fires on 42 to 56% of empty frames. Since conf >= 0.65 skips TrackNet, those
  wrong detections are never cross-checked (T2 result).
- TrackNet fires on 21.6% of frames with no visible shuttle at the deploy threshold
  (T1 result). Threshold tuning or trajectory filtering could cut this.
- Inference/training mismatches: YOLO runs at 416 (trained 640) with a square squash;
  TrackNet input is a square squash of 16:9; TrackNet threshold is on logits
  (`> 0.5` means p > 0.62); TrackNet-only detections get a hard-coded conf of 0.7.
- Scoring engine: floor impact counts as a hit, no max-speed gate; correction API
  doesn't end the game, move serve, or snapshot side mapping; no correction endpoint.
- Session: abandoned live session blocks the server; missing chunk stalls live scoring.
- Frontend: `live.tsx` deletes chunk on failed upload; upload never sends `mode`;
  poller ignores `starting`/`loading`.
- Docs drift (backend README fixed in T10): PROJECTINFO.md, court_mapping README, E2E report test files,
  `shuttle_config.json` paths.

## 6. Noticed, not fixed

- `dataset.yaml` files point at `/mnt/d/Personal Projects/...`.
- `llm/landing_detector.py` is unused.
- T7 track selection lives only in `ShuttleTracker.predict_window` (what the app
  uses). The unbatched `predict_frame` / `_detect_tracknet` path still takes the
  plain argmax.
- The side-court rule assumes neighbouring courts sit beside the main court. Courts
  directly behind it are not filtered (their landings mostly fail `_is_low`).

## 7. Verification commands

- T1: `backend/ubenv/bin/python <scratchpad>/tracknet_size_eval.py` prints a table
  for both sizes; DONE when the table is recorded in section 8.
- Scoring tests: `cd backend && ubenv/bin/python -m pytest llm/test_scoring_corrections.py -q`

## 8. Session log

### 2026-11-30

- Full context review of code, weights, dataset, and docs. Learned that the training
  machine is gone, so `claudette_trained/` is the only copy of the weights.
- T1: evaluated `tracknetv2_best.pth` on `tracknetv2_split/test` (4,200 sequences,
  every 3rd; 3,474 visible, 726 not visible; 1280x720; fp16 on RTX 2060, ~7 min).

  | metric | 256 | 512 |
  | --- | --- | --- |
  | detected (logit > 0.5, deploy rule) | 84.5% | 50.3% |
  | argmax within 5 / 10 / 20 px (orig) | 62.5 / 82.8 / 87.0% | 49.6 / 59.6 / 63.9% |
  | detected and within 10 px | 78.9% | 42.9% |
  | median error, visible (orig px) | 4.0 | 5.0 |
  | training metric (5 px in heatmap space) | 86.9% | 60.6% |
  | false positives on not-visible frames | 21.6% | 24.9% |

  The 256 training metric (86.9%) matches the 87.7% val accuracy stored in the
  checkpoint, which confirms 256 as the training size.
- T2: evaluated `yolo_obb_finetune/weights/best.pt` on `merged_split/test`, conf 0.25,
  fp16, batch 16. Public = every 3rd `test_*` frame (1280x720); own = all `v1`
  (1080x1920 portrait) and `v2` (1920x1080) frames. Own test frames come from the
  same two videos as the own training frames (rally-aware split), so they are
  somewhat optimistic, and the empty-frame sample there is only 40.

  Public test (3,481 with shuttle, 739 without):

  | variant | det % | <=10 px | <=20 px | conf >= .65 | FP on empty | ms/frame |
  | --- | --- | --- | --- | --- | --- | --- |
  | deployed (416 squash, runs at 640) | 84.0 | 57.6 | 58.7 | 73.0 | 42.5 | 13.6 |
  | true 416 | 79.4 | 52.0 | 52.4 | 60.3 | 43.3 | 11.6 |
  | 640 squash | 84.0 | 59.4 | 60.7 | 66.9 | 48.8 | 12.5 |
  | native letterbox 640 | 91.2 | 58.5 | 59.1 | 80.0 | 55.6 | 11.7 |

  Own footage (338 with shuttle, 40 without):

  | variant | det % | <=10 px | <=20 px | conf >= .65 | FP on empty | ms/frame |
  | --- | --- | --- | --- | --- | --- | --- |
  | deployed (416 squash, runs at 640) | 73.4 | 43.5 | 44.7 | 36.4 | 50.0 | 15.9 |
  | true 416 | 52.4 | 42.9 | 44.7 | 35.2 | 40.0 | 10.2 |
  | 640 squash | 45.3 | 40.5 | 41.7 | 33.7 | 20.0 | 12.8 |
  | native letterbox 640 | 71.0 | 62.1 | 64.2 | 58.9 | 12.5 | 22.4 |

  ms/frame includes resize/letterbox preprocessing; native is slower on own
  footage only because the frames are 1080p.

### 2026-12-01

- T3: ran each model alone on every frame of `video/Match_Video.mp4` (6,762 frames,
  1080p, 59 fps) through the deployed `ShuttleTracker.predict_window` path.
  - YOLO-OBB: box on 100% of frames; 98.4% sit in one 40 px cell around (515, 408),
    a static white light/reflector on a background pole; 99.7% have conf >= 0.65.
    Median frame-to-frame movement 0 px.
  - TrackNet: detection on 51.3% of frames; 30.5% of consecutive-frame moves exceed
    150 px, so it often jumps between objects (frequently the far courts, y ~560).
  - The two models agree within 50 px on only 1.9% of frames where both fire.
  - Model time: YOLO 22.3 ms/frame, TrackNet 16.7 ms/frame (batched, fp16), so
    TrackNet is not the slower model in this setup.
- User reviewed both videos: TrackNet detects real shuttles correctly, and its
  "jumps" are mostly real shuttles on neighbouring courts. YOLO-OBB never marks a
  shuttle; its detection is a light source. Direction: TrackNet becomes the shuttle
  detector, and the remaining problem is restricting it to the main court.
- T4: YOLO-OBB alone on held-out broadcast footage (TrackNetV2 `Test/match1`, 11 clips
  joined into `model_comparision/Broadcast_Test_match1.mp4`, 4,222 frames, 720p),
  scored against the match's ground-truth CSVs: detected on 79.4% of visible frames,
  72.6% within 10 px, wrong object 5.1% of detections, false detections 8.2% of empty
  frames, no static lock-on. So the model works on broadcast footage and fails on the
  user's venue footage: a domain gap, which supports retraining with own-venue data.
  (This match scores better than the 3-match T2 average of 57.6% within 10 px.)
- T4b: TrackNet alone on the same broadcast video: detected on 86.3% of visible
  frames, 82.5% within 10 px, wrong object 2.1%, false detections 13.5% of empty
  frames, 14.3 ms/frame. TrackNet beats YOLO-OBB on broadcast too, except for
  slightly more false detections when no shuttle is in frame.
- T7 design, measured offline on dumped heatmap peaks (every blob with logit > 0,
  scratchpad `dump_peaks.py` / `sim.py` / `combo.py`), stride 2 like production:
  - Fastest true shuttle in the broadcast ground truth: 134 px/frame at 720p 30 fps
    (99.9th percentile 112), so 0.2 frame heights per 30 fps frame is the jump limit.
  - Match_Video has 2+ shuttles in the heatmap on 847 frames, so argmax often
    picks the wrong one.
  - A 3D "court volume" mask does nothing for the low phone camera (it covers 100%
    of peaks; 99% on broadcast) and was dropped. Floor-projecting pixels below the
    horizon and rejecting |y| > 3.05 + 3 m works: it removes 54% of Match_Video
    peaks while losing only 0.31% of true broadcast shuttles.

  | variant | broadcast det / <=10 px / wrong / FP-empty | Match_Video jumps > 0.14H/f | Match_Video floor-level outside lines |
  | --- | --- | --- | --- |
  | argmax (before) | 86.0 / 82.1 / 2.3 / 14.1 | 26.3% | 49% of picks |
  | side-court rule + track | 87.0 / 83.2 / 1.9 / 15.1 | 0.0% | 1% of picks |
- T7 rerun through the real pipeline (`score_video.py`, saved corners):
  - Broadcast: 10 points over 11 rally clips, final 7-3 (T6: 8 points, 6-2). The
    clip 6 landing is now called at frame 2498, before the cut (T6: 2522, in the next
    server's hand). Clip 10 now scores. Still wrong: frame 20 (still shuttle at the
    very start), clips 7 and 9 get no point, and clip 1's landing is credited 11
    frames into clip 2 (correct spot, the "vanished" rule just waits 10 frames).
  - Match_Video: 3 points (T6: 0), all IN on the near half (frames 1174, 1890,
    6164), plus 2 rallies aborted as lost. The first point checked visually: the
    shuttle drops just past the net on the near side, where the cross is.
- T11 replay results (`backend/phone_scoring/replay.py`, rally counted right if a
  point lands within -2.5/+3 s of the true end on the right half):

  | engine | phone right / in time / extra | broadcast right / in time / extra |
  | --- | --- | --- |
  | app (base) | 2/7, 2/7, 1 | 8/11, 9/11, 2 |
  | fix1+2+3 | 2/7, 3/7, 3 | 9/11, 9/11, 2 |
  | fix1+2+3, wait 0.5 s | 2/7, 3/7, 1 | 7/11, 7/11, 1 |

  fix1 catches R5 (the shuttle levelled off for its last step) but also fires on
  far-half shuttles that TrackNet loses near the far player (false points at 17,
  30.4 and 34.5 s; the 30.4 s one steals R3). fix2 changes nothing measurable.
  Tracker picks within 1.5 s of each true landing: R2, R3, R5 have low detections
  at the landing; R1 (far half), R4 (wide, off-frame), R6 (short at the net) and R7
  (at the near player's feet) have no TrackNet peak below y 700 at all. The low
  phone camera (about 1.2 m, behind the baseline) makes far landings tiny and near
  landings large and blurred, unlike the elevated broadcast view TrackNet was
  trained on.
- T11 final settings, phone replay (broadcast not checked, per the user):

  | engine | phone right / in time / extra |
  | --- | --- |
  | app (base) | 2/7, 2/7, 1 |
  | fix1-3, 10-frame wait (replay bug: fps unset) | 2/7, 3/7, 3 |
  | fix1-3, 0.5 s wait | 2/7, 3/7, 0 (R3 ends early on a far-half call) |
  | + far-half wait 1.5 s | 2/7, 2/7, 0 (junk at frame 1900 cancels R3) |
  | + reach cap 0.5 H (final) | 3/7, 3/7, 0 |

  Stable for cap 0.4 to 0.8, wait 0.4 to 0.6 s, far wait 1.5 to 2.0 s; without fix1
  R5 is lost. The real pipeline gives points at 20.65, 32.33 and 53.93 s, all near
  half IN, final 0-3.
- T11 effect on the broadcast video (user asked after the phone check; real pipeline
  run, matches the replay; `phone_scoring/runs/exp/Broadcast_Test_match1_*`):
  app 8/11 right + 2 false points (0.6 s, 99.4 s), final 8-3; new rules 9/11 right +
  3 false points (0.6 s, 53.2 s, 130.8 s), final 9-3. Gained B7 (87.9 s) and B8
  (111.2 s, but B8's true half is uncertain: its last visible position is mid-air at
  the net). Lost B10 (the app called it at 119.2 s). The 99.4 s false point is gone;
  53.2 s (mid-B4, far half) and 130.8 s (mid-B11, on the line) are new. B4 is called
  1.2 s later (66.3 vs 65.1 s).
- T11 v2, after the user's broadcast review (v1 issues: point in the first second,
  false points at 0:55 and 2:10, missed out-landings at 1:56 and 2:02). Causes and
  changes in `phone_scoring/engine_exp.py`:
  - First-second point: a stray far detection plus the shuttle in the server's hand
    looked like a net crossing, then "came to rest". Rest now needs real flight
    (>= 2 detections 0.1 H away) earlier in the same rally.
  - 1:56 / 2:02 misses: the shuttle lay still but detection jitter (3 to 5 px/frame)
    broke "5 steps under 3 px/frame". Rest is now "within 1% of frame height of
    its centre for 0.2 s, low, and arrived from above" (the last condition stops the
    top of a high shot, which also hangs still, at 133.3 s).
  - 0:55 / 2:10 false points: fix2 measured against the old candidate, so a clean
    flight away from it was discarded. It now measures against the previous
    accepted detection, and 3 ignored detections forming a moving flight take over.
  - Replay: phone 3/7 right, 0 false; broadcast 11/11 right, 0 false (v1: 9/11, 3
    false). Real pipeline matches. Stable for rest radius 0.8 to 1.2%, takeover 3 to
    4 detections, motion 0.07 to 0.10 H; sensitive to rest time (0.15 s adds a phone
    false point, 0.25 s loses 2 broadcast rallies). Tuned on these two videos only.
  - Tooling: `phone_scoring/trace.py` prints the engine state per frame over chosen
    seconds of a cached video.

### 2026-12-01 (T11 merge)
- User approved the v2 scored videos. Merged the rules into `ScoringEngine`:
  reach check while a landing is pending (with takeover by a moving chain),
  descent judged over 16 frames, vanish wait in seconds (0.5 s, far half 1.5 s),
  and the cluster "came to rest" rule replacing the 5 slow steps. Removed
  `_STILL_SPEED`, `_STILL_FRAMES`, `_GONE_FRAMES` and `_slow_count`; the tests
  now use `_gone_frames()`. Scoring tests pass (6); replay with the app engine
  matches v2 exactly on both videos.
- Earlier the same day: cleaned `phone_scoring/` (deleted runs/, the rebuilt
  broadcast video and caches of Python bytecode), committed and pushed it (1d96ac7).
- User does not want `phone_scoring/` in git: untracked it, added it to
  .gitignore, and deleted engine_exp.py, trace.py and make_broadcast_gt.py. It
  is still in the history of pushed commit 1d96ac7.
