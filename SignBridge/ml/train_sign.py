"""Extract a consent/licensed corpus subset, then fit and test without shared signer groups."""

import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from app.vision import Vision, SignModel, temporal_features
from app.audio import ROOT

KNOWN = ("help", "friend", "hello")
# Explicit signer prefixes only. Exclude every unnamed file.
GROUPS = {"krishnaraj": "train", "manideep": "val", "nachiketh": "test"}
NEG = {"train": ("bird",), "val": ("cat",), "test": ("fish",)}
N = 12


def extract(archive, task, cache):
    reader = Vision(task)
    rows = []
    seen = set()
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as temp:
        for name in sorted(z.namelist()):
            p = Path(name)
            if p.suffix.lower() not in (".mp4", ".mov"):
                continue
            group = next((g for g in GROUPS if p.stem.lower().startswith(g)), None)
            if group is None:
                continue
            part = GROUPS[group]
            word = p.parent.name.partition(".")[2].lower()
            if word not in (*KNOWN, *NEG[part]):
                continue
            raw = z.read(name)
            digest = hashlib.sha256(raw).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            clip = Path(temp) / ("clip" + p.suffix)
            clip.write_bytes(raw)
            cap = cv2.VideoCapture(str(clip))
            try:
                length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                want = np.linspace(0, length - 1, N).round().astype(int)
                frames = []
                for i in range(length):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if i in want:
                        small = cv2.resize(
                            frame, (round(frame.shape[1] * 320 / frame.shape[0]), 320)
                        )
                        frames.append(reader.frame(small)[0])
                if len(frames) != N:
                    raise ValueError(f"Incomplete sequence: {name}")
                rows.append(
                    (
                        name,
                        digest,
                        group,
                        part,
                        word if word in KNOWN else "unknown",
                        np.array(frames),
                    )
                )
            finally:
                cap.release()
    np.savez_compressed(
        cache,
        seq=np.stack([r[-1] for r in rows]),
        meta=np.array([r[:-1] for r in rows]),
    )
    reader.engine.close()


def train(cache):
    with np.load(cache, allow_pickle=False) as d:
        seq, meta = d["seq"], d["meta"]
    names, digests, groups, splits, labels = meta.T
    for split in ("train", "val", "test"):
        if set(labels[splits == split]) != set((*KNOWN, "unknown")):
            raise ValueError(f"Missing class in {split}")
    tr = splits == "train"
    val = splits == "val"
    X = np.array([temporal_features(s) for s in seq])
    # All model selection uses validation only. No augmentation before splitting.
    from sklearn.metrics import f1_score

    path = ROOT / "models/sign.npz"
    best = None
    for rad in (0.3, 0.5, 0.8, 1.2, 2.0):
        np.savez_compressed(
            path,
            examples=X[tr],
            y=labels[tr],
            labels=np.unique(labels),
            temp=0.12,
            radius=rad,
        )
        model = SignModel(path)
        pred = [max((p := model.predict(s)), key=p.get) for s in seq[val]]
        value = f1_score(labels[val], pred, average="macro", zero_division=0)
        if best is None or value > best[0]:
            best = (value, rad)
    np.savez_compressed(
        path,
        examples=X[tr],
        y=labels[tr],
        labels=np.unique(labels),
        temp=0.12,
        radius=best[1],
    )
    model = SignModel(path)
    hold = splits == "test"
    pred = [max((p := model.predict(s)), key=p.get) for s in seq[hold]]
    out = {
        "labels": model.params["labels"].tolist(),
        "radius": best[1],
        "validation_macro_f1": best[0],
        "report": classification_report(
            labels[hold], pred, output_dict=True, zero_division=0
        ),
        "confusion": confusion_matrix(
            labels[hold], pred, labels=model.params["labels"]
        ).tolist(),
        "predictions": list(zip(names[hold].tolist(), labels[hold].tolist(), pred)),
        "splits": {s: int(sum(splits == s)) for s in ("train", "val", "test")},
    }
    (ROOT / "results/sign-training.json").write_text(json.dumps(out, indent=2))
    with (ROOT / "results/sign-manifest.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["source_member", "sha256", "filename_group", "split", "target"])
        w.writerows(meta)
    print(out["report"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cache", type=Path)
    a.add_argument("--archive", type=Path)
    a.add_argument("--task", type=Path, default=ROOT / "models/gesture_recognizer.task")
    args = a.parse_args()
    if args.archive:
        extract(args.archive, args.task, args.cache)
    train(args.cache)
