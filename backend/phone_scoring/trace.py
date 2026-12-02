"""Print engine state per stride frame over time ranges of a cached video.
    ubenv/bin/python phone_scoring/trace.py dets_X.json 'a-b,c-d' (seconds) [JSON kwargs]"""
import sys, json, io, contextlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from engine_exp import ExpScoringEngine
from model2.train_and_track import ShuttleTracker
cache, ranges = sys.argv[1], sys.argv[2]
opts = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
c = json.load(open(HERE / cache)); fps = c["fps"]
spans = [tuple(float(v) * fps for v in r.split("-")) for r in ranges.split(",")]
with contextlib.redirect_stdout(io.StringIO()):
    eng = ExpScoringEngine(tracknet_weights=None, tracking_mode="tracknet", detect_stride=c["stride"], **opts)
    eng.players.update = lambda f, ct: {}; eng._batched = True; eng.tracker.fps = fps
    eng.apply_manual_corners(c["corners"])
frame = np.zeros((c["h"], c["w"], 3), np.uint8)
peaks = {int(k): [tuple(p) for p in v] for k, v in c["dets"].items()}
tr = ShuttleTracker(device="cpu"); tr.fps = fps
for w0 in range(0, c["frames"], 32):
    n = min(32, c["frames"] - w0); dets = {}
    if eng._cooldown < n:
        for i in range(w0, w0 + n):
            if i % c["stride"] == 0:
                p = tr._pick_on_track(peaks[i], i, c["h"]) if i in peaks else None
                dets[i] = (p, 0.7 if p else 0.0, "tracknet")
    for i in range(w0, w0 + n):
        d = dets.get(i)
        with contextlib.redirect_stdout(io.StringIO()) as o:
            ev = eng.process_frame(frame, i, det=d)
        msg = o.getvalue().strip().replace("\n", " | ")
        if ev is not None:
            msg += f" EVENT {ev.verdict.value} {ev.reason}"
        if any(a <= i <= b for a, b in spans) and (i in dets or msg):
            cx = ""
            if d and d[0]:
                try: cx = f"cx={eng.court.to_court(*d[0])[0]:+.1f}"
                except Exception: pass
            print(f"{i:5d} {i/fps:6.2f}s det={d[0] and (round(d[0][0]), round(d[0][1]))} {cx} {eng.state.rally_state[:5]} "
                  f"cand={eng._landing_cand and eng._landing_cand[0]} {msg[:110]}")
