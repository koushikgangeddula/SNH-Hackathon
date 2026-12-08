from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import GestureRecognizer, GestureRecognizerOptions

SHORTCUTS = {"Thumb_Up": "yes", "Thumb_Down": "no", "Open_Palm": "stop"}
SLOTS = 2
WIDTH = 2 * 46


class Vision:
    def __init__(self, path: Path):
        self.engine = GestureRecognizer.create_from_options(
            GestureRecognizerOptions(
                base_options=BaseOptions(model_asset_path=str(path)), num_hands=2
            )
        )

    def frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        r = self.engine.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        slots = np.zeros((SLOTS, 46))
        wrists = {}
        for points, side in zip(r.hand_landmarks, r.handedness):
            key = side[0].category_name
            if key in wrists:
                continue
            points = np.array([[p.x, p.y] for p in points])
            wrist = points[0]
            wrists[key] = wrist.tolist()
            scale = max(0.025, np.linalg.norm(points[9] - wrist))
            slots[int(key == "Right")] = np.r_[
                1, wrist, scale, ((points - wrist) / scale).ravel()
            ]
        label, score = "unknown", 0.0
        if len(r.gestures) == 1 and r.gestures[0]:
            cat = r.gestures[0][0]
            label, score = SHORTCUTS.get(cat.category_name, "unknown"), cat.score
        return slots.ravel(), wrists, label, float(score)


def temporal_features(frames):
    seq = np.array(frames)
    # Fixed capture count, ordered spatial bins, net displacement and visibility.
    bins = np.array_split(seq, 4)
    return np.concatenate(
        [b.mean(axis=0) for b in bins] + [seq[-2:].mean(0) - seq[:2].mean(0)]
    )


class SignModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.params = dict(d)

    def predict(self, frames):
        from scipy.special import softmax

        p = self.params
        v = temporal_features(frames)
        d = np.sqrt(np.mean((p["examples"] - v) ** 2, axis=1))
        labels = p["labels"]
        distances = np.array(
            [np.sort(d[p["y"] == label])[:2].mean() for label in labels]
        )
        scores = softmax(-distances / float(p["temp"]))
        # Absolute out-of-distribution rejection complements softmax margins.
        if distances.min() > float(p["radius"]):
            return {"unknown": 1.0}
        return dict(zip(labels.tolist(), map(float, scores)))
