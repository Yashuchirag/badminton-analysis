"""Run the app's scoring pipeline on a video with manual corners.
Writes <out>/<stem>_frames.csv (per-frame detection + engine state), <stem>_events.csv,
and optionally <stem>_scored.mp4 (H.264). Engine prints go to stdout.

    ubenv/bin/python <this> --video video/Match_Video.mp4 --corners '[[..],..]' --out DIR [--video-out]
"""
import argparse, csv, json, subprocess, sys
from collections import deque
from pathlib import Path
import cv2, numpy as np

BACKEND = Path("/root/Personal_Projects/Badminton_Analysis/game-tracker/backend")
sys.path.insert(0, str(BACKEND)); sys.path.insert(0, str(BACKEND / "llm"))
import os; os.chdir(BACKEND)
import main
from session import BATCH_WINDOW
from llm.scoring_engine import ScoringEngine, Verdict

WHITE, GREEN, RED, YELLOW, GREY = (255,255,255), (0,220,0), (0,0,255), (0,255,255), (170,170,170)

def open_writer(path, w, h, fps):
    cmd = ["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s",f"{w}x{h}","-r",f"{fps}","-i","-",
           "-c:v","libx264","-preset","veryfast","-crf","23","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)

def panel(frame, lines):
    w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0][0] for t, _ in lines) + 30
    cv2.rectangle(frame, (10, 10), (10 + w, 26 + 36 * len(lines)), (0, 0, 0), -1)
    for k, (t, c) in enumerate(lines):
        cv2.putText(frame, t, (22, 44 + 36 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.9, c, 2, cv2.LINE_AA)

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--corners", required=True)
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--video-out", action="store_true")
ap.add_argument("--mode", default="singles")
ap.add_argument("--engine", default="exp", choices=["base", "exp"], help="exp = phone_scoring/engine_exp.py")
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
stem = Path(a.video).stem

sys.path.insert(0, str(BACKEND / "phone_scoring"))
from engine_exp import ExpScoringEngine
engine = (ExpScoringEngine if a.engine == "exp" else ScoringEngine)(**main._engine_kwargs(a.mode, main.DETECT_STRIDE))
engine.apply_manual_corners(json.loads(a.corners))
cap = cv2.VideoCapture(a.video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
w, h = int(cap.get(3)), int(cap.get(4))
engine.tracker.fps = fps
writer = open_writer(a.out / f"{stem}_scored.mp4", w, h, fps) if a.video_out else None
fr = csv.writer(open(a.out / f"{stem}_frames.csv", "w", newline=""))
fr.writerow(["frame", "x", "y", "src", "rally", "hitter", "s0", "s1"])
ev_f = open(a.out / f"{stem}_events.csv", "w", newline=""); evw = csv.writer(ev_f)
evw.writerow(["frame", "time_s", "verdict", "court_x", "court_y", "px", "py", "score_after", "reason"])
trail, banner, banner_until, marker = deque(), None, -1, None
idx = 0
while True:
    window = []
    while len(window) < BATCH_WINDOW:
        ok, f = cap.read()
        if not ok: break
        window.append(f)
    if not window: break
    dets = engine.precompute_detections(window, idx)
    for frame in window:
        ev = engine.process_frame(frame, idx, det=dets.get(idx))
        st = engine.state
        s = engine.last_shuttle
        real = s is not None and s[3] != "interp"
        fr.writerow([idx, f"{s[0]:.0f}" if real else "", f"{s[1]:.0f}" if real else "", s[3] if real else "",
                     st.rally_state, st.last_hitter_side or "", st.score[0], st.score[1]])
        if ev is not None:
            evw.writerow([idx, f"{idx/fps:.2f}", ev.verdict.value, f"{ev.court_x:.2f}", f"{ev.court_y:.2f}",
                          f"{ev.pixel_x:.0f}", f"{ev.pixel_y:.0f}", f"{st.score[0]}-{st.score[1]}", ev.reason])
            banner = (f"{ev.verdict.value} -> {st.score[0]}-{st.score[1]}", GREEN)
            banner_until, marker = idx + int(3 * fps), (int(ev.pixel_x), int(ev.pixel_y))
        if writer:
            out = engine.draw_court_boundaries(frame)
            if real: trail.append((idx, int(s[0]), int(s[1])))
            while trail and idx - trail[0][0] > int(0.5 * fps): trail.popleft()
            for p, q in zip(trail, list(trail)[1:]):
                if q[0] - p[0] <= engine._HIT_GAP_MAX: cv2.line(out, p[1:], q[1:], GREEN, 2, cv2.LINE_AA)
            if s is not None: cv2.circle(out, (int(s[0]), int(s[1])), 14, GREEN, 2, cv2.LINE_AA)
            t = idx / fps
            lines = [(f"SCORE {st.score[0]} - {st.score[1]}", WHITE),
                     (f"rally: {st.rally_state}  hitter: {st.last_hitter_side or '-'}", WHITE),
                     (f"t = {int(t//60)}:{t%60:05.2f}  frame {idx}", GREY)]
            if banner and idx <= banner_until:
                lines.append(banner); cv2.drawMarker(out, marker, RED, cv2.MARKER_TILTED_CROSS, 40, 4)
            panel(out, lines)
            writer.stdin.write(out.tobytes())
        idx += 1
if writer:
    writer.stdin.close(); writer.wait()
ev_f.close()
print(f"DONE {idx} frames, score {engine.state.score}")
