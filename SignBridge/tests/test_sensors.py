import unittest, base64, io
from PIL import Image
import numpy as np
from app.contracts import Burst
from app.service import Service
from app.audio import ROOT
from app.track import Tracker


class Sensors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Service()

    @classmethod
    def tearDownClass(cls):
        cls.s.models["camera"].engine.close()

    def test_real_audio(self):
        r = self.s.run(
            Burst.model_validate_json((ROOT / "web/examples/yes.json").read_text())
        )
        self.assertEqual(r["text"], "yes")
        self.assertIn("microphone", [v["source"] for v in r["evidence"]])

    def test_stationary_tone(self):
        x = np.ones(16000, dtype="<i2") * 10000
        r = self.s.run(Burst(pcm=base64.b64encode(x.tobytes()).decode()))
        self.assertEqual(r["state"], "clarify")

    def test_no_hand_in_textured_scene(self):
        # Geometric control target for the image detector, not fake recognizer scores.
        f = io.BytesIO()
        Image.fromarray(
            ((np.indices((100, 100)).sum(0) // 10 % 2) * 255).astype("uint8")
        ).convert("RGB").save(f, "JPEG")
        r = self.s.run(
            Burst(frames=[{"t": 0, "jpeg": base64.b64encode(f.getvalue()).decode()}])
        )
        self.assertIn("no visible hand", r["events"])
        self.assertEqual(r["state"], "clarify")

    def test_nonoverlap(self):
        with self.assertRaises(ValueError):
            Burst(frames=[{"t": 2000, "jpeg": "abcd"}], pcm="abcd")

    def test_model_selection_low_budget(self):
        from app.policy import choose, Route

        r = [
            Route("camera", "camera", 10, 0.8, 0.95),
            Route("fast", "mic", 1, 0.8, 0.8),
        ]
        self.assertEqual(choose(r, 4), [])

    def test_motion_blocks_extrapolation(self):
        t = Tracker()
        t.step(0, [0.2, 0.2])
        t.step(100, [0.3, 0.3])
        self.assertEqual(t.step(200, None, 1)["kind"], "missing")
