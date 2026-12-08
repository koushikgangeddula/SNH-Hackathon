"""One-second, 16 kHz closed-vocabulary keyword recognizers."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
RATE = 16000


@lru_cache
def mel_bank():
    mel = lambda hz: 2595 * np.log10(1 + hz / 700)
    hz = 700 * (10 ** (np.linspace(mel(80), mel(7600), 34) / 2595) - 1)
    freq = np.fft.rfftfreq(512, 1 / RATE)
    return np.maximum(
        0,
        np.minimum(
            (freq - hz[:-2, None]) / np.diff(hz)[:-1, None],
            (hz[2:, None] - freq) / np.diff(hz)[1:, None],
        ),
    ).T


def levels(samples):
    x = np.asarray(samples, dtype=float)
    blocks = np.array_split(x, 20)
    rms = np.array([np.sqrt(np.mean(b * b)) for b in blocks])
    contrast = 20 * np.log10(
        (np.percentile(rms, 90) + 1e-5) / (np.percentile(rms, 10) + 1e-5)
    )
    return float(
        np.clip((contrast - 2) / 15, 0, 1)
        * np.clip(rms.max() / 0.025, 0, 1)
        * (1 - np.mean(abs(x) >= 0.99))
    )


def features(samples, size):
    x = np.zeros(RATE)
    n = min(RATE, len(samples))
    x[:n] = samples[:n]
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    power = abs(np.fft.rfft(frames * np.hanning(400), 512)) ** 2
    spec = np.log(np.maximum(power @ mel_bank(), 1e-8))
    # Relative level reduces speaker-distance sensitivity.
    spec -= spec.max()
    bins = 6 if size == "fast" else 12
    return np.concatenate([g.mean(axis=0) for g in np.array_split(spec, bins)])


class KeywordModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.params = dict(data)
        self.labels = self.params["labels"].tolist()
        self.size = str(self.params["size"])

    def predict(self, samples):
        p = self.params
        x = (features(samples, self.size) - p["mean"]) / p["scale"]
        h = np.maximum(0, x @ p["w1"] + p["b1"])
        scores = softmax((h @ p["w2"] + p["b2"]) / p["temperature"])
        return dict(zip(self.labels, map(float, scores)))
