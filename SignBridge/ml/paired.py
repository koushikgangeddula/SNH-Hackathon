"""Paired routing trial on a single reproducible camera outage; repeated timing only."""

import argparse, json
from unittest.mock import patch
from contextlib import nullcontext
import numpy as np
from PIL import Image, ImageOps
from app.audio import ROOT
from app.service import Service
from app.contracts import Burst
from app.track import Tracker
from ml.experiments import encoded


def run(photo):
    service = Service()
    im = Image.open(photo).convert("RGB")
    im.thumbnail((300, 300))
    black = encoded(Image.new("RGB", im.size))
    good = encoded(im)
    audio = json.loads((ROOT / "web/examples/yes.json").read_text())["pcm"]
    frames = lambda imgs: [dict(t=i * 80, jpeg=x) for i, x in enumerate(imgs)]
    covered = Burst(frames=frames([black] * 6), pcm=audio)
    service.run(covered)
    trials = []
    for i in range(20):
        for policy in ("fixed", "adaptive") if i % 2 else ("adaptive", "fixed"):
            c = (
                patch("app.service.choose", return_value=["camera", "full"])
                if policy == "fixed"
                else nullcontext()
            )
            with c:
                r = service.run(covered)
            trials.append(
                {
                    "rep": i,
                    "policy": policy,
                    "ms": r["server_ms"],
                    "correct": r.get("text") == "yes",
                }
            )
    both = Image.new("RGB", (2 * im.width, im.height))
    both.paste(im)
    both.paste(ImageOps.mirror(im), (im.width, 0))
    double = service.run(Burst(frames=frames([encoded(both)])))
    gap = service.run(Burst(frames=frames([good] * 3 + [black] * 2 + [good] * 2)))
    timeline = [
        s
        for s in gap["tracking"]
        if s["side"]
        == next(s["side"] for s in gap["tracking"] if s["kind"] == "observed")
    ]
    # Cross-domain check on held-out ISL wrists, with the reference interval frozen on Libras.
    with np.load(ROOT / "results/amrita-features.npz") as d:
        data = d["seq"][d["meta"][:, 3] == "test"]
    original = []
    predicted = []
    within = []
    for seq in data:
        for side in seq.reshape(12, 2, 46).transpose(1, 0, 2):
            for i in range(2, len(side)):
                if not all(side[i - 2 : i + 1, 0]):
                    continue
                tr = Tracker()
                tr.step(0, side[i - 2, 1:3])
                tr.step(100, side[i - 1, 1:3])
                est = tr.step(200, None)
                err = float(np.linalg.norm(side[i, 1:3] - est["point"]))
                original.append(float(np.linalg.norm(side[i, 1:3] - side[i - 1, 1:3])))
                predicted.append(err)
                within.append(err <= est["reference_radius90"])
    result = {
        "outage_trials": trials,
        "double_hand": {"state": double["state"], "events": double["events"]},
        "gap_timeline": timeline,
        "isl_transfer": {
            "n": len(original),
            "hold": np.mean(original),
            "estimated": np.mean(predicted),
            "radius_coverage": np.mean(within),
        },
    }
    (ROOT / "results/paired.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photo")
    run(parser.parse_args().photo)
