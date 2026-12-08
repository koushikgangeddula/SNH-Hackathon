"""Domain-specific wrist calibration on train/validation groups in the Amrita manifest."""

import json
import numpy as np
from app.audio import ROOT


def windows(sequences, gap):
    velocities = []
    displacements = []
    for seq in sequences:
        for side in seq.reshape(12, 2, 46).transpose(1, 0, 2):
            for t in range(1, len(side) - gap):
                if not all(side[t - 1 : t + gap + 1, 0]):
                    continue
                velocities.append(gap * (side[t, 1:3] - side[t - 1, 1:3]))
                displacements.append(side[t + gap, 1:3] - side[t, 1:3])
    return np.array(velocities), np.array(displacements)


def run():
    with np.load(ROOT / "results/amrita-features.npz") as d:
        parts = d["meta"][:, 3]
        seq = d["seq"]
    cfg = {}
    report = []
    for gap in (1, 2, 3):
        v, d = windows(seq[parts == "train"], gap)
        gain = float(np.clip(np.sum(v * d) / np.sum(v * v), 0, 1))
        v, d = windows(seq[parts == "val"], gap)
        radius = float(np.quantile(np.linalg.norm(d - v * gain, axis=1), 0.90))
        cfg[str(gap)] = {
            "gain": gain,
            "radius": radius,
            "source": "Amrita validation wrists",
        }
        v, d = windows(seq[parts == "test"], gap)
        err = np.linalg.norm(d - v * gain, axis=1)
        report.append(
            {
                "gap": gap,
                "n": len(d),
                "gain": gain,
                "hold": float(np.linalg.norm(d, axis=1).mean()),
                "prediction": float(err.mean()),
                "coverage": float(np.mean(err <= radius)),
            }
        )
    (ROOT / "models/isl-tracker.json").write_text(json.dumps(cfg, indent=2))
    (ROOT / "results/isl-tracker.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
