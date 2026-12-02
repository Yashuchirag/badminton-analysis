"""Run the app's tracker (TrackNet + side-court filter) over a video once and save
every candidate peak per stride frame, so scoring-rule experiments can be replayed
in seconds. replay.py redoes the track pick, mirroring the engine's cooldown skips.

    ubenv/bin/python phone_scoring/cache_dets.py --video video/Match_Video.mp4 --corners '[[..]..]'
"""
import argparse, json, sys
from pathlib import Path
import cv2

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
sys.path.insert(0, str(BACKEND)); sys.path.insert(0, str(BACKEND / "llm"))
import main
from session import BATCH_WINDOW
from model2.train_and_track import ShuttleTracker
from court_mapping.geometry import fit_homography
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--corners", required=True)
a = ap.parse_args()
H = fit_homography(np.array(json.loads(a.corners), np.float32)).H
tracker = ShuttleTracker(tracknet_weights=str(BACKEND / main.TRACKNET_WEIGHTS), device=main.DEVICE)
cap = cv2.VideoCapture(a.video)
tracker.fps = fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
h, w = int(cap.get(4)), int(cap.get(3))
dets, idx = {}, 0
pick = tracker._pick_on_track
def record(peaks, t, h_):
    dets[t] = [[round(x, 1), round(y, 1), round(l, 2)] for x, y, l in peaks]
    return pick(peaks, t, h_)
tracker._pick_on_track = record
while True:
    window = []
    while len(window) < BATCH_WINDOW:
        ok, f = cap.read()
        if not ok: break
        window.append(f)
    if not window: break
    pos = [k for k in range(len(window)) if (idx + k) % main.DETECT_STRIDE == 0]
    tracker.predict_window(window, pos, mode="tracknet", first_frame_idx=idx, court_H=H)
    idx += len(window)
json.dump({"video": a.video, "stride": main.DETECT_STRIDE, "corners": json.loads(a.corners), "fps": fps, "w": w, "h": h,
           "frames": idx, "dets": dets}, open(HERE / f"dets_{Path(a.video).stem}.json", "w"))
print(f"cached peaks for {len(dets)} stride frames, {sum(map(len, dets.values()))} peaks")
