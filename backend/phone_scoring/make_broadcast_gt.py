"""Ground truth for the joined broadcast video: each dataset clip is one rally and
its last visible shuttle position is the landing. Writes broadcast_ground_truth.csv
in the same format as ground_truth.csv."""
import csv, subprocess, sys
from pathlib import Path
import numpy as np, cv2
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from court_mapping.geometry import fit_homography
M = HERE.parent / "model2/dataset/TrackNetV2_Dataset/Test/match1"
H = fit_homography(np.array([[391.9,255.4],[910.9,285.7],[817.6,716.6],[46.3,660.4]], np.float32)).H
out = csv.writer(open(HERE / "broadcast_ground_truth.csv", "w", newline=""))
out.writerow(["rally", "start_s", "end_s", "landing_half", "note"])
start = 0
for k, v in enumerate(sorted((M / "video").glob("*.mp4")), 1):
    n = int(subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
          "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(v)]))
    vis = [r for r in csv.DictReader(open(M / "csv" / f"{v.stem}_ball.csv")) if r["Visibility"] == "1"]
    last = vis[-1]
    x, y = float(last["X"]), float(last["Y"])
    cx = cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), H)[0, 0, 0]
    f = start + int(last["Frame"])
    out.writerow([f"B{k}", f"{start/30:.2f}", f"{f/30:.2f}", "near" if cx < 0 else "far",
                  f"{v.stem} last visible frame {f} at ({x:.0f},{y:.0f}), court x {cx:.2f} m"])
    start += n
