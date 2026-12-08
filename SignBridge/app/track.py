"""Short-gap wrist tracking in normalized image coordinates, scoped to one turn."""

import json
import numpy as np
from app.audio import ROOT


class Tracker:
    def __init__(self, config=None):
        self.config = config or json.loads((ROOT / "models/tracker.json").read_text())
        self.obs = []
        self.gap = 0

    def step(self, t, point, motion=0.0):
        if point is not None:
            residual = None
            if self.gap and self.obs:
                est = self.estimate(t, motion, self.gap + 1)
                if est:
                    residual = float(np.linalg.norm(np.asarray(point) - est["point"]))
                self.obs = []  # reacquire; old velocity must not bridge the outage
            self.obs = (self.obs + [(t, np.asarray(point, dtype=float))])[-2:]
            self.gap = 0
            return {
                "kind": "observed",
                "point": list(map(float, point)),
                "recovery_error": residual,
            }
        self.gap += 1
        return self.estimate(t, motion, self.gap) or {"kind": "missing"}

    def estimate(self, t, motion, gap):
        if len(self.obs) < 2 or gap > 3 or motion > 0.65:
            return None
        (t0, p0), (t1, p1) = self.obs
        dt = t1 - t0
        if not 0 < dt or not 0 < t - t1 <= 450:
            return None
        ratio = (t - t1) / dt
        if ratio > 3.5:
            return None
        cfg = self.config[str(min(3, gap))]
        point = np.clip(p1 + cfg["gain"] * ratio * (p1 - p0), 0, 1)
        return {
            "kind": "inferred",
            "point": point.tolist(),
            "reference_radius90": cfg["radius"],
            "age_ms": t - t1,
            "basis": "last two observed wrists; "
            + cfg.get("source", "Libras validation trajectories"),
        }
