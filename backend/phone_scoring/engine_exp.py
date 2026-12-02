"""Experimental scoring-rule changes for phone footage (T11).

ExpScoringEngine subclasses the app's ScoringEngine and overrides only what is
being tried, so the diff to merge back into llm/scoring_engine.py stays obvious.

  fix1  "descending" is judged over the last ~16 frames of track, not the last step
  fix2  while a landing is pending, a detection the shuttle couldn't have reached
        from the previous accepted detection is ignored (reach capped at reach_cap H)
  fix3  the "vanished" wait is gone_s seconds (far_gone_s on the far half), not
        a frame count
  rest  "came to rest" = detections staying within rest_r H of their centre for
        rest_s seconds, low, after the shuttle travelled motion_d H earlier in the
        same rally (replaces "5 steps under 3 px/frame", which detection jitter breaks)
"""
import sys
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND)); sys.path.insert(0, str(BACKEND / "llm"))
from llm.scoring_engine import ScoringEngine  # noqa: E402
from model2.train_and_track import TRACK_MAX_SPEED, TRACK_MIN_RADIUS  # noqa: E402


class ExpScoringEngine(ScoringEngine):
    _DESCENT_SPAN = 16   # frames of track used to judge "descending" (fix 1)

    def __init__(self, *args, fix1=True, fix2=True, fix3=True, gone_s=0.5,
                 far_gone_s=1.5, reach_cap=0.5, rest=True, rest_s=0.2, rest_r=0.01,
                 motion_s=1.0, motion_d=0.1,
                 takeover_n=3, takeover_v=0.01, rest_from_above=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.fix1, self.fix2, self.fix3 = fix1, fix2, fix3
        self.gone_s, self.far_gone_s, self.reach_cap = gone_s, far_gone_s, reach_cap
        self.rest, self.rest_s, self.rest_r = rest, rest_s, rest_r
        self.motion_s, self.motion_d = motion_s, motion_d
        self.takeover_n, self.takeover_v = takeover_n, takeover_v
        self.rest_from_above = rest_from_above
        self._ignored = []          # consecutive detections fix 2 ignored: (frame_idx, x, y)
        if rest:
            self._STILL_FRAMES = 10 ** 9   # the base "came to rest" rule is replaced
        self._landing_cand = None   # (frame_idx, x, y) of a low, descending detection
        self._rally_dets = []       # (frame_idx, x, y) accepted during this rally

    def _descent_speed(self):
        """Net downward px/frame over the recent track, not just the last step."""
        last_t, _, last_y = self._traj[-1]
        old = [p for p in self._traj if last_t - p[0] <= self._DESCENT_SPAN]
        t0, _, y0 = old[0]
        return (last_y - y0) / (last_t - t0) if last_t > t0 else 0.0

    def _reach(self, dt):
        h = self._frame_height or 1080
        r = TRACK_MIN_RADIUS + TRACK_MAX_SPEED * 30.0 / self.tracker.fps * dt
        if self.reach_cap is not None:
            r = min(r, self.reach_cap)
        return r * h

    def _at_rest(self):
        """(x, y) where the shuttle has come to rest after real flight, else None."""
        h, fps = self._frame_height, self.tracker.fps
        d = self._rally_dets
        best = None
        for k in range(2, len(d) + 1):
            pts = np.array([p[1:] for p in d[-k:]])
            c = pts.mean(axis=0)
            if np.hypot(*(pts - c).T).max() > self.rest_r * h:
                break
            best = (k, c)
        if best is None:
            return None
        k, c = best
        first_f = d[-k][0]
        if d[-1][0] - first_f < self.rest_s * fps or not self._is_low(c[1]):
            return None
        moved = [p for p in d[:-k] if first_f - p[0] <= self.motion_s * fps
                 and np.hypot(p[1] - c[0], p[2] - c[1]) >= self.motion_d * h]
        if len(moved) < 2:
            return None
        # It must have come down into the spot: the top of a high shot also
        # hangs still for a moment, but the shuttle arrives there from below.
        before = [p[2] for p in d[:-k][-3:]]
        if self.rest_from_above and np.median(before) >= c[1]:
            return None
        return tuple(c)

    def _ignored_flight(self, frame_idx, pos):
        """Record an ignored detection; True once the ignored ones form a moving flight."""
        h, step = self._frame_height or 1080, 30.0 / self.tracker.fps
        if self._ignored:
            pf, px, py = self._ignored[-1]
            dt = frame_idx - pf
            d = np.hypot(pos[0] - px, pos[1] - py)
            if dt > self._HIT_GAP_MAX or d > self._reach(dt) or d < self.takeover_v * h * step * dt:
                self._ignored = []
        self._ignored.append((frame_idx, pos[0], pos[1]))
        return len(self._ignored) >= self.takeover_n

    def process_frame(self, frame, frame_idx, det=None):
        active = self.state.rally_state == "RALLY_ACTIVE"
        # Fix 2: while a landing is pending, a detection the shuttle couldn't
        # have reached from the previous accepted one is something else.
        if (self.fix2 and active and det is not None and det[0] is not None
                and self._landing_cand is not None and self._last_det is not None):
            lf, lx, ly = self._last_det[:3]
            if np.hypot(det[0][0] - lx, det[0][1] - ly) > self._reach(frame_idx - lf):
                if not self._ignored_flight(frame_idx, det[0]):
                    det = (None, 0.0, "none")
                else:   # a real flight elsewhere: the rally is still on
                    self._ignored, self._landing_cand = [], None
            else:
                self._ignored = []
        if self.fix3:
            wait = self.gone_s
            if (self.far_gone_s is not None and self._last_det is not None
                    and self._court_side(self._last_det[1:3]) == "RIGHT"):
                wait = self.far_gone_s
            self._GONE_FRAMES = max(1, round(wait * self.tracker.fps))
        n_hist = len(self.state.history)
        ev = super().process_frame(frame, frame_idx, det=det)

        if len(self.state.history) != n_hist or self.state.rally_state != "RALLY_ACTIVE":
            self._landing_cand = None
            self._rally_dets, self._ignored = [], []
            return ev
        if self._last_det is None or self._last_det[0] != frame_idx:
            return ev
        f, x, y, conf, src, vy = self._last_det
        self._rally_dets.append((f, x, y))
        if self.fix1:
            vy = self._descent_speed()
            self._last_det = (f, x, y, conf, src, vy)
        low_desc = self._is_low(y) and vy >= self._DESCENDING_THRESHOLD
        self._landing_cand = (f, x, y) if low_desc else None
        if self.rest:
            spot = self._at_rest()
            if spot is not None:
                self._landing_cand, self._rally_dets = None, []
                return self._finish_rally(frame_idx, spot[0], spot[1], conf, src,
                                          how="came to rest")
        return ev
