import base64, io, unittest
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app
from app.service import Service
from app.contracts import Burst
from tempfile import TemporaryDirectory


class API(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = TestClient(app)
        cls.c.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.c.__exit__(None, None, None)

    def test_health(self):
        self.assertIn("full", self.c.get("/api/health").json()["available"])

    def test_absent(self):
        self.assertEqual(self.c.post("/api/turn", json={}).json()["state"], "clarify")

    def test_invalid(self):
        for payload in (
            {"frames": [{"t": 0, "jpeg": "!!!!"}]},
            {"pcm": "AA=="},
            {"motion": [{"t": 5, "rotation": -1, "acceleration": 0}]},
            {"other": 1},
        ):
            self.assertEqual(self.c.post("/api/turn", json=payload).status_code, 422)

    def test_obstruction(self):
        f = io.BytesIO()
        Image.new("RGB", (64, 64)).save(f, "JPEG")
        r = self.c.post(
            "/api/turn",
            json={
                "frames": [{"t": 0, "jpeg": base64.b64encode(f.getvalue()).decode()}]
            },
        ).json()
        self.assertEqual(r["state"], "clarify")
        self.assertIn("camera dark, uniform or unstable", r["events"])

    def test_load_failure(self):
        with TemporaryDirectory() as p:
            s = Service(p)
            self.assertEqual(len(s.faults), 4)
            self.assertEqual(s.run(Burst())["state"], "clarify")
