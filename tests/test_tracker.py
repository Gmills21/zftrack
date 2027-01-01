"""The association rules and the metrics, on hand-made positions."""
import unittest
import numpy as np
from zftrack import metrics, policy, runs
from zftrack.tracker import BIG, MISSING, NearestNeighbour, Tracker, run

CFG = runs.load_config()
P = CFG["tracker"]


def clip(paths, fps, drop=()):
    """paths: functions t -> (x, y, heading). drop: (animal, t0, t1) intervals without a detection. Lasts 2 s."""
    t = np.arange(int(2 * fps)) / fps
    truth = np.array([[(*p(s), 1.0) for p in paths] for s in t], float)
    seen = lambda a, s: not any(a == d and u <= s < v for d, u, v in drop)
    dets = [np.array([truth[i, a, :3] for a in range(len(paths)) if seen(a, s)]).reshape(-1, 3) for i, s in enumerate(t)]
    return np.arange(len(t)), t, dets, truth


def still(x, y):
    return lambda t: (x, y, 0)


def ids(rows):
    return {r.track for r in rows}


class Association(unittest.TestCase):
    def test_one_configuration_serves_two_frame_rates(self):
        for fps in (12.5, 50):
            f, t, d, g = clip([lambda t: (50 + 60 * t, 60, 0), lambda t: (250 - 60 * t, 200, np.pi)], fps)
            s = metrics.score(g, run(Tracker(P), f, t, d), f, t)
            self.assertEqual((s["idsw"], s["matched"]), (0, 2 * len(f)))

    def test_speed_gate_depends_on_time_not_frames(self):
        jump = np.array([[50 + P["gate_floor"] + P["max_speed_per_s"] * .03, 50, 0]])
        tr = Tracker(dict(P, miss_cost=1e5))  # look at the gate alone, not the cost limit
        tr.step(0, 0.0, np.array([[50.0, 50, 0]]))
        self.assertGreaterEqual(tr._costs(jump, .01)[0, 0], BIG)
        self.assertLess(tr._costs(jump, .05)[0, 0], BIG)

    def test_resting_animal_keeps_its_id_when_another_bursts_past(self):
        before, after = np.array([[100.0, 100, 0], [130, 100, 0]]), np.array([[160.0, 100, 0], [130, 100, 0]])
        tr = Tracker(P)
        for i in range(10):
            tr.step(i, i / 50, before)
        self.assertEqual({r.track: r.det for r in tr.step(10, .2, after) if r.track <= 2}, {1: 0, 2: 1})

    def test_global_assignment_beats_greedy(self):
        """Animal 1 bursts left. Its resting neighbour is closer to where it was than its own new position is."""
        before, after = np.array([[100.0, 100, 0], [130, 100, 0]]), np.array([[60.0, 100, 0], [130, 100, 0]])
        got = {}
        for name, tr in (("nearest", NearestNeighbour(CFG["nearest"])), ("ours", Tracker(P))):
            for i in range(10):
                tr.step(i, i / 50, before)
            got[name] = {r.track: r.det for r in tr.step(10, .2, after)}
        self.assertEqual((got["ours"][1], got["ours"][2]), (0, 1))
        self.assertEqual(got["nearest"][1], 1)

    def test_short_gap_keeps_the_id_and_long_gap_ends_the_track(self):
        for gap, n in ((.6 * P["max_missing_s"], 1), (1.3 * P["max_missing_s"], 2)):
            f, t, d, _ = clip([still(100, 100)], 50, [(0, .5, .5 + gap)])
            rows = run(Tracker(P), f, t, d)
            self.assertEqual(len(ids(rows)), n)
            self.assertTrue(any(r.state == MISSING and "missing" in r.flags for r in rows))

    def test_equal_rivals_after_a_gap_are_flagged_and_not_guessed(self):
        """Two animals vanish; one detection returns exactly between them."""
        for refuse in (True, False):
            tr = Tracker(dict(P, fragment_on_ambiguity=refuse))
            for i in range(15):
                tr.step(i, i / 50, np.array([[100.0, 100, 0], [112, 100, 0]]) if i < 10 else [])
            old = [r for r in tr.step(15, .3, np.array([[106.0, 100, 0]])) if r.track in (1, 2)]
            self.assertTrue(all("ambiguous" in r.flags for r in old))
            self.assertEqual(any(r.det >= 0 for r in old), not refuse)

    def test_single_false_detection_is_not_reported(self):
        f, t, d, _ = clip([still(100, 100)], 50)
        d[30] = np.vstack([d[30], [200, 200, 0]])
        self.assertEqual(len(ids(run(Tracker(P), f, t, d))), 1)

    def test_time_must_increase(self):
        tr = Tracker(P)
        tr.step(0, 0.0, np.array([[1.0, 1, 0]]))
        with self.assertRaises(ValueError):
            tr.step(1, 0.0, np.array([[1.0, 1, 0]]))


class Metrics(unittest.TestCase):
    def setUp(self):
        self.f, self.t, self.d, self.g = clip([still(100, 100), still(200, 200)], 50)
        self.rows = run(Tracker(P), self.f, self.t, self.d)

    def score(self, **k):
        return metrics.score(self.g, self.rows, self.f, self.t, **k)

    def swap(self):
        for r in self.rows:
            if r.frame >= 50:
                r.track = {1: 2, 2: 1}[r.track]

    def test_perfect_tracks(self):
        s = self.score()
        self.assertEqual((s["idsw"], s["transfers"], s["breaks"], s["false"], s["matched"]), (0, 0, 0, 0, 200))
        self.assertEqual(metrics.pool([s])["idf1"], 1)

    def test_swap_and_new_ids_are_told_apart(self):
        self.swap()
        s = self.score()
        self.assertEqual((s["idsw"], s["transfers"], s["swaps"], s["breaks"]), (2, 2, 1, 0))
        for r in self.rows:
            r.track += 10 * (r.frame >= 50)
        s = self.score()
        self.assertEqual((s["idsw"], s["transfers"], s["breaks"]), (2, 0, 2))

    def test_cutting_tracks_hides_moves_but_not_id_changes(self):
        self.swap()
        a = self.score()
        for r in self.rows:
            r.track = r.track * 100 + r.frame // 10
        b = self.score()
        self.assertEqual((a["transfers"], b["transfers"]), (2, 0))
        self.assertGreater(b["idsw"], a["idsw"])
        self.assertLess(metrics.pool([b])["idf1"], metrics.pool([a])["idf1"])

    def test_unflagged_moves_are_counted_separately(self):
        self.swap()
        for r in self.rows:
            r.flags = {"ambiguous"} if r.track == 1 and 45 < r.frame < 55 else set()
        q = metrics.pool([self.score()])
        self.assertEqual((q["transfers"], q["unflagged_transfers"]), (2, 1))

    def test_unresolvable_identity_is_not_scored(self):
        self.swap()
        lost = np.zeros(self.g.shape[:2], bool)
        lost[48:52] = True
        s = self.score(lost=lost)
        self.assertEqual((s["idsw"], s["transfers"], s["idf1_ok"]), (0, 0, False))

    def test_detector_score_ignores_hidden_heads(self):
        self.g[:, 1, 3] = 0
        s = metrics.detection(self.g, [x[:1] for x in self.d])
        self.assertEqual((s["tp"], s["fp"], s["fn"]), (100, 0, 0))

    def test_shared_abstention_acts_only_after_a_gap_with_a_rival(self):
        for x, n in ((120, 3), (250, 2)):
            f, t, d, _ = clip([still(100, 100), still(x, 100)], 50, [(0, 1.0, 1.2)])
            rows = policy.abstain(run(NearestNeighbour(dict(CFG["nearest"], max_step=10)), f, t, d), 40)
            self.assertEqual(len(ids(rows)), n)


if __name__ == "__main__":
    unittest.main()
