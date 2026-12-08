import json
import logging
import time
from collections import Counter
from pathlib import Path
from threading import Lock

import numpy as np
from app.audio import KeywordModel, ROOT, levels
from app.contracts import Burst, decode
from app.policy import Route, choose, fuse
from app.track import Tracker
from app.vision import SignModel, Vision

logger = logging.getLogger("signbridge")


def elapsed(start):
    return (time.perf_counter() - start) * 1000


class Service:
    def __init__(self, folder=None):
        self.folder = Path(folder or ROOT / "models")
        self.models = {}
        self.faults = {}
        self.lock = Lock()
        for name, cls, file in [
            ("fast", KeywordModel, "audio-fast.npz"),
            ("full", KeywordModel, "audio-full.npz"),
            ("camera", Vision, "gesture_recognizer.task"),
            ("isl", SignModel, "sign.npz"),
        ]:
            try:
                self.models[name] = cls(self.folder / file)
            except Exception as exc:
                self.faults[name] = type(exc).__name__
                logger.warning("Unavailable model %s (%s)", name, type(exc).__name__)
        self.cost = {"fast": 2.0, "full": 3.0, "camera": 30.0, "isl": 1.0}

    def run(self, burst: Burst):
        start = time.perf_counter()
        frames, x = decode(burst)
        # Serialize access to a shared native recognizer and timing estimates.
        with self.lock:
            return self._run(burst, frames, x, start)

    def _run(self, b, frames, x, start):
        events = []
        evidence = []
        timings = {}
        tracklog = []
        motion = (
            float(
                np.median(
                    [
                        min(1, max(s.acceleration / 9, s.rotation / 150))
                        for s in b.motion
                    ]
                )
            )
            if b.motion
            else None
        )
        light = [float(im.mean()) for _, im in frames]
        # Contrast protects against a uniformly bright or dark covered lens.
        visual = [
            min(1, l / 42, float(im.std()) / 18) for l, (_, im) in zip(light, frames)
        ]
        qv = float(np.mean(visual)) * (1 - 0.6 * (motion or 0)) if visual else 0.0
        qa = levels(x) if len(x) else 0.0
        if not frames:
            events.append("camera absent")
        elif qv < 0.35:
            events.append("camera dark, uniform or unstable")
        if not len(x):
            events.append("microphone absent")
        elif qa < 0.35:
            events.append("audio quiet or low contrast")
        if motion is None:
            events.append("IMU unavailable")
        routes = []
        if (
            frames
            and "camera" in self.models
            and (b.mode != "isl" or "isl" in self.models)
        ):
            routes.append(
                Route("camera", "camera", self.cost["camera"] * len(frames), qv, 0.95)
            )
        for name, merit in [("fast", 0.80), ("full", 0.92)]:
            if name in self.models and len(x):
                routes.append(Route(name, "mic", self.cost[name], qa, merit))
        picked = choose(routes, b.budget_ms)
        if not picked:
            events.append("no viable route within estimated budget")
        # A failed second verifier should not silently endorse a single-channel result.
        runtime_failure = False
        for name in picked:
            tick = time.perf_counter()
            try:
                if name == "camera":
                    calibration = (
                        json.loads((self.folder / "isl-tracker.json").read_text())
                        if b.mode == "isl"
                        else None
                    )
                    trackers = {k: Tracker(calibration) for k in ("Left", "Right")}
                    seq = []
                    votes = Counter()
                    seen = 0
                    for (t, im), vis in zip(frames, visual):
                        f, wrists, label, score = self.models["camera"].frame(im)
                        seq.append(f)
                        for side, tr in trackers.items():
                            record = tr.step(t, wrists.get(side), motion or 0.0)
                            tracklog.append({"t": t, "side": side, **record})
                        if wrists:
                            seen += 1
                        if len(wrists) > 1 and b.mode == "shortcuts":
                            events.append("multiple hands: use one for a shortcut")
                        votes[label] += score if label != "unknown" else 1.0
                        if label != "unknown":
                            votes["unknown"] += 1 - score
                    if not seen:
                        events.append("no visible hand")
                    if b.mode == "isl":
                        if len(seq) != 12:
                            events.append("ISL requires 12 frames")
                            p = {"unknown": 1.0}
                        else:
                            p = self.models["isl"].predict(seq)
                    else:
                        p = {k: v / len(frames) for k, v in votes.items()}
                    evidence.append(("camera", p, qv * seen / len(frames)))
                else:
                    evidence.append(("microphone", self.models[name].predict(x), qa))
            except (ValueError, RuntimeError, OSError) as exc:
                runtime_failure = True
                events.append(f"{name} inference unavailable")
                logger.warning("Inference failure %s (%s)", name, type(exc).__name__)
            timings[name] = elapsed(tick)
            unit = timings[name] / (len(frames) if name == "camera" else 1)
            self.cost[name] = 0.8 * self.cost[name] + 0.2 * max(0.05, unit)
        verdict = fuse(evidence)
        if runtime_failure:
            verdict = fuse([])
        return dict(
            **verdict,
            mode=b.mode,
            route=picked,
            events=list(dict.fromkeys(events)),
            model_faults=self.faults,
            evidence=[{"source": s, "scores": p, "quality": q} for s, p, q in evidence],
            quality={
                "camera": qv if frames else None,
                "microphone": qa if len(x) else None,
                "phone_motion": motion,
            },
            tracking=tracklog,
            compute_ms=timings,
            server_ms=elapsed(start),
            version="0.1.0",
        )
