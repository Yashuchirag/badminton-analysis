"""Replay cached detections through a scoring engine and score it against
ground_truth.csv (phone) or the accepted broadcast points.

    ubenv/bin/python phone_scoring/replay.py [--engine base|exp] [--quiet]
"""
import argparse, contextlib, csv, io, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from engine_exp import ExpScoringEngine, ScoringEngine  # noqa: E402
from llm.scoring_engine import Verdict  # noqa: E402
from model2.train_and_track import ShuttleTracker  # noqa: E402
from session import BATCH_WINDOW  # noqa: E402



def replay(cls, cache, quiet=True):
    c = json.load(open(HERE / cache))
    with contextlib.redirect_stdout(io.StringIO()) as log:
        eng = cls(tracknet_weights=None, mode="singles", tracking_mode="tracknet", detect_stride=2)
        eng.players.update = lambda frame, court: {}
        eng._batched = True
        eng.tracker.fps = c["fps"]
        eng.apply_manual_corners(c["corners"])
        frame = np.zeros((c["h"], c["w"], 3), np.uint8)
        peaks = {int(k): [tuple(p) for p in v] for k, v in c["dets"].items()}
        tr = ShuttleTracker(device="cpu")
        tr.fps = c["fps"]
        events = []
        for w0 in range(0, c["frames"], BATCH_WINDOW):
            n = min(BATCH_WINDOW, c["frames"] - w0)
            dets = {}
            if eng._cooldown < n:   # same skip as precompute_detections
                for i in range(w0, w0 + n):
                    if i % c["stride"] == 0:
                        p = tr._pick_on_track(peaks[i], i, c["h"]) if i in peaks else None
                        dets[i] = (p, 0.7 if p else 0.0, "tracknet")
            for i in range(w0, w0 + n):
                ev = eng.process_frame(frame, i, det=dets.get(i))
                if ev is not None and ev.verdict in (Verdict.IN, Verdict.OUT):
                    events.append((i, ev.verdict.value, ev.court_x, ev.reason))
    if not quiet:
        print(log.getvalue())
    return events, c["fps"]


def score(events, fps, gt_file):
    gt = list(csv.DictReader(open(HERE / gt_file)))
    used, hits = set(), []
    for g in gt:
        end = float(g["end_s"])
        m = [e for e in events if end - 2.5 <= e[0] / fps <= end + 3.0 and e[0] not in used]
        ok = m and (m[0][2] < 0) == (g["landing_half"] == "near")
        if m: used.add(m[0][0])
        hits.append((g["rally"], g["end_s"], f"{m[0][0]/fps:.1f}s {'near' if m[0][2] < 0 else 'far'}" if m else "-", "OK" if ok else "MISS"))
    extra = [e for e in events if e[0] not in used]
    return hits, extra


ap = argparse.ArgumentParser()
ap.add_argument("--engine", default="exp", choices=["base", "exp"])
ap.add_argument("--quiet", action="store_true")
ap.add_argument("--phone-only", action="store_true")
ap.add_argument("--opts", default="{}", help="JSON kwargs for ExpScoringEngine, e.g. {\"fix2\": false}")
a = ap.parse_args()
import functools
cls = functools.partial(ExpScoringEngine, **json.loads(a.opts)) if a.engine == "exp" else ScoringEngine

for name, cache, gt_file in (("PHONE", "dets_Match_Video.json", "ground_truth.csv"),
                              ("BROADCAST", "dets_Broadcast_Test_match1.json", "broadcast_ground_truth.csv"))[:1 if a.phone_only else 2]:
    ev, fps = replay(cls, cache)
    hits, extra = score(ev, fps, gt_file)
    print(f"{name} ({a.engine}): {sum(h[3] == 'OK' for h in hits)}/{len(hits)} rallies right, "
          f"{sum(h[2] != '-' for h in hits)}/{len(hits)} with a point in time, {len(extra)} extra points")
    if not a.quiet:
        for h in hits: print("  ", *h)
        for e in extra: print("   extra", f"{e[0]/fps:.1f}s", e[1], f"x={e[2]:.2f}", e[3])
