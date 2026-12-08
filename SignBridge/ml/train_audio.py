"""Usage: python -m ml.train_audio /path/to/mini_speech_commands.zip"""

import hashlib
import io
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import classification_report, log_loss
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from app.audio import features, ROOT, RATE


def read_audio(z, name):
    sr, x = wavfile.read(io.BytesIO(z.read(name)))
    if sr != RATE or x.ndim != 1 or x.dtype != np.int16:
        raise ValueError(name)
    return np.pad(x.astype(float) / 32768, (0, max(0, RATE - len(x))))[:RATE]


def partition(speaker):
    bucket = int(hashlib.sha256(speaker.encode()).hexdigest()[:8], 16) % 100
    return "test" if bucket < 20 else "val" if bucket < 35 else "train"


def inventory(z):
    rows = []
    for path in sorted(z.namelist()):
        if not path.startswith("mini_speech_commands/") or not path.endswith(".wav"):
            continue
        _, word, file = path.split("/")
        speaker = file.split("_nohash_")[0]
        rows.append(
            (
                path,
                word if word in ("yes", "no", "stop") else "unknown",
                speaker,
                partition(speaker),
            )
        )
    return rows


def ece(probs, truth):
    conf = probs.max(1)
    hit = probs.argmax(1) == truth
    return sum(
        mask.mean() * abs(hit[mask].mean() - conf[mask].mean())
        for j in range(10)
        if (mask := (np.minimum((conf * 10).astype(int), 9) == j)).any()
    )


def train(archive):
    out = {}
    with zipfile.ZipFile(archive) as z:
        rows = inventory(z)
        labels = np.array([r[1] for r in rows])
        parts = np.array([r[3] for r in rows])
        for size, hidden in [("fast", 24), ("full", 80)]:
            start = time.perf_counter()
            X = np.array([features(read_audio(z, r[0]), size) for r in rows])
            train, val, test = (parts == s for s in ("train", "val", "test"))
            scaler = StandardScaler().fit(X[train])
            X = scaler.transform(X)
            net = MLPClassifier(
                hidden_layer_sizes=(hidden,),
                max_iter=65,
                random_state=19,
                batch_size=96,
                alpha=0.4,
                learning_rate_init=0.001,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                net.fit(X[train], labels[train])
            logits = lambda x: (
                np.maximum(0, x @ net.coefs_[0] + net.intercepts_[0]) @ net.coefs_[1]
                + net.intercepts_[1]
            )
            lv = logits(X[val])
            T = minimize_scalar(
                lambda t: log_loss(
                    labels[val], softmax(lv / t, axis=1), labels=net.classes_
                ),
                bounds=(0.25, 6),
                method="bounded",
            ).x
            p = softmax(logits(X[test]) / T, axis=1)
            file = ROOT / "models" / f"audio-{size}.npz"
            np.savez_compressed(
                file,
                size=size,
                labels=net.classes_,
                mean=scaler.mean_,
                scale=scaler.scale_,
                w1=net.coefs_[0],
                w2=net.coefs_[1],
                b1=net.intercepts_[0],
                b2=net.intercepts_[1],
                temperature=T,
            )
            out[size] = dict(
                temperature=T,
                held_out=classification_report(
                    labels[test], net.classes_[p.argmax(1)], output_dict=True
                ),
                ece=ece(p, np.searchsorted(net.classes_, labels[test])),
                bytes=file.stat().st_size,
                splits={
                    s: {
                        "clips": sum(r[3] == s for r in rows),
                        "speakers": len({r[2] for r in rows if r[3] == s}),
                    }
                    for s in ("train", "val", "test")
                },
                elapsed_s=time.perf_counter() - start,
                epochs=net.n_iter_,
                warnings=[str(w.message) for w in caught],
            )
            print(size, out[size]["held_out"]["macro avg"], flush=True)
    (ROOT / "results/audio-training.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    train(Path(sys.argv[1]))
