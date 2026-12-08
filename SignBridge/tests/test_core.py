import unittest
from app.policy import Route, choose, fuse
from app.track import Tracker


class Core(unittest.TestCase):
    def test_conflict(self):
        self.assertEqual(
            fuse([("camera", {"yes": 0.9}, 1), ("mic", {"no": 0.9}, 1)])["state"],
            "clarify",
        )

    def test_never_invent(self):
        for items in (
            [],
            [("mic", {"unknown": 1}, 1)],
            [("camera", {"yes": 0.52, "no": 0.48}, 1)],
        ):
            self.assertEqual(fuse(items)["state"], "clarify")

    def test_budget(self):
        r = [Route("fast", "mic", 10, 0.9, 0.8), Route("full", "mic", 40, 0.9, 0.96)]
        self.assertEqual(choose(r, 12), ["fast"])
        self.assertEqual(choose(r, 100), ["full"])
        self.assertEqual(choose(r, 5), [])

    def test_short_gap(self):
        t = Tracker()
        self.assertEqual(t.step(0, [0.2, 0.3])["kind"], "observed")
        t.step(80, [0.25, 0.3])
        self.assertEqual(t.step(160, None)["kind"], "inferred")
        self.assertEqual(t.step(240, None, 1)["kind"], "missing")
        self.assertEqual(t.step(800, None)["kind"], "missing")
        self.assertEqual(t.step(880, [0.4, 0.5])["kind"], "observed")
        self.assertEqual(t.step(960, None)["kind"], "missing")
