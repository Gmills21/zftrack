"""The artificial scenes, and the head detector on them."""
import unittest
import numpy as np
from zftrack import evaluate, metrics, synthetic


class Scenes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = synthetic.make_scene(fish=6, seconds=10, seed=3)
        cls.xy = cls.s.truth[..., :2]

    def test_same_seed_same_scene(self):
        a, b, c = (synthetic.make_scene(fish=2, seconds=1, seed=s) for s in (1, 1, 2))
        self.assertTrue((a.frames == b.frames).all() and (a.truth == b.truth).all())
        self.assertFalse((a.truth == c.truth).all())

    def test_has_crossings_bursts_and_occlusions(self):
        step = np.hypot(*np.diff(self.xy, axis=0).transpose(2, 0, 1))
        self.assertGreater(step.max(), 20)            # sudden movement, pixels per frame
        self.assertGreater((step < .01).mean(), .5)   # mostly at rest
        d = np.hypot(*(self.xy[:, :, None] - self.xy[:, None]).transpose(3, 0, 1, 2)) + 1e3 * np.eye(6)
        self.assertLess(d.min(), 10)                  # heads meet
        hidden = self.s.truth[..., 3] == 0
        self.assertTrue(hidden.any() and not hidden.all(0).any())  # hidden for a while, never for the whole clip

    def test_animals_stay_inside(self):
        self.assertTrue((self.xy > 0).all() and (self.xy < 360).all())

    def test_eyes_are_paired_and_darkest(self):
        im = synthetic.draw_fish((120, 120), 60, 60, 0.0)
        gap = round(synthetic.EYE_HALF_GAP)
        self.assertGreater(min(im[60 - gap, 60], im[60 + gap, 60]), im[60, 60 - round(synthetic.TRUNK_CENTRE)] + .2)
        self.assertLess(im[60, 60], .1)               # clear between the eyes


class Detector(unittest.TestCase):
    def test_finds_heads_and_their_direction(self):
        truth, det, _ = evaluate.scene_detections((3, 0))
        s = metrics.pool_detection([metrics.detection(truth, det)])
        self.assertGreater(s["recall"], .9)
        self.assertGreater(s["precision"], .9)
        turn = []
        for g, d in zip(truth, det):
            for x in g[g[:, 3] > 0]:
                j = np.hypot(*(d[:, :2] - x[:2]).T).argmin() if len(d) else None
                if j is not None and np.hypot(*(d[j, :2] - x[:2])) < 12:
                    turn.append(abs((d[j, 2] - x[2] + np.pi) % (2 * np.pi) - np.pi))
        self.assertLess(np.median(turn), np.radians(10))


if __name__ == "__main__":
    unittest.main()
