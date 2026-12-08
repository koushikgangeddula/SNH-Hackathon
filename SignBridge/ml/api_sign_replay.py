"""Transport-level replay of every held-out ISL clip through the production endpoint."""

import csv
import json
import sys
import tempfile
import zipfile
from pathlib import Path
import base64
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.audio import ROOT
from app.main import app


def run(archive):
    trials = []
    with (ROOT / "results/sign-manifest.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    with (
        zipfile.ZipFile(archive) as z,
        tempfile.TemporaryDirectory() as temp,
        TestClient(app) as api,
    ):
        for r in rows:
            name = r["source_member"]
            file = Path(temp) / ("clip" + Path(name).suffix)
            file.write_bytes(z.read(name))
            cap = cv2.VideoCapture(str(file))
            frames = []
            try:
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                indices = set(np.linspace(0, count - 1, 12).round().astype(int))
                for i in range(count):
                    ok, im = cap.read()
                    if not ok:
                        break
                    if i not in indices:
                        continue
                    h, w = im.shape[:2]
                    shape = (320, min(640, max(16, round(320 * h / w))))
                    resized = cv2.resize(im, shape)
                    valid, buf = cv2.imencode(
                        ".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 66]
                    )
                    if not valid:
                        raise ValueError(name)
                    frames.append(
                        {"jpeg": base64.b64encode(buf).decode(), "t": 165 * len(frames)}
                    )
            finally:
                cap.release()
            response = api.post("/api/turn", json={"mode": "isl", "frames": frames})
            response.raise_for_status()
            result = response.json()
            trials.append(
                dict(
                    file=name,
                    target=r["target"],
                    state=result["state"],
                    text=result.get("text"),
                    score=result["score"],
                    ms=result["server_ms"],
                )
            )
    (ROOT / "results/api-sign.json").write_text(json.dumps(trials, indent=2))
    print([(r["target"], r["text"]) for r in trials])


if __name__ == "__main__":
    run(sys.argv[1])
