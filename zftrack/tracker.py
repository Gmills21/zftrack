"""Temporal association: which detection belongs to which fish.

Standalone: needs only NumPy and SciPy. Positions are in pixels (any length unit works if the settings
use it too), times in seconds, angles in radians. Limits are per second, not per frame, so one
configuration can serve different frame rates.

States:  tentative -> confirmed <-> missing -> terminated
         (tentative tracks that miss for `tentative_missing_s` are dropped and never reported)
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

TENTATIVE, CONFIRMED, MISSING, TERMINATED = "tentative", "confirmed", "missing", "terminated"
BIG = 1e6


def _rows(dets) -> np.ndarray:
    d = np.asarray(dets, float)
    return d if d.size else np.empty((0, 3))  # a frame may have no detections


@dataclass
class Row:
    """One track in one frame. `det` is the detection index, or -1 while missing (last known position)."""
    frame: int
    t: float
    track: int
    state: str
    x: float
    y: float
    heading: float
    det: int
    cost: float = np.nan
    margin: float = np.inf  # heuristic: extra cost of the best rival assignment. NOT a probability
    flags: set = field(default_factory=set)


class Track:
    def __init__(self, tid, t, det):
        self.id, self.t, self.seen, self.hits, self.state = tid, t, t, 1, TENTATIVE
        self.heading = det[2]
        self.pos = np.array(det[:2], float)
        self.motion = {}  # owned by the motion model


class RestBurst:
    """Heavy-tailed step cost for animals that rest, then burst.

    cost = a*log(1 + (d/s)^2) + 2*log(s/s0),  s = s0 + spread * gap
    This is the shape of a Student-t step density. Because it is concave in distance, "one fish
    stayed, the other jumped" is cheaper than "both moved a bit", which suits animals that move in bursts.
    With `glide`, d is the smaller of the distances to the last position and to a constant-velocity
    prediction, so a burst already under way is followed.
    """

    def __init__(self, p):
        self.p = p

    def start(self, k):
        k.motion = dict(v=np.zeros(2), last=k.pos.copy())

    def cost(self, k, xy, gap):
        p, s0 = self.p, self.p["noise"]
        d = np.hypot(*(xy - k.motion["last"]).T)
        if p["glide"]:
            tau = p["glide_tau_s"]
            d = np.minimum(d, np.hypot(*(xy - k.motion["last"] - k.motion["v"] * tau * (1 - np.exp(-gap / tau))).T))
        s = s0 + p["spread_per_s"] * gap
        return p["tail"] * np.log1p((d / s) ** 2) + 2 * np.log(s / s0)

    def update(self, k, xy, gap):
        k.motion = dict(v=(xy - k.motion["last"]) / gap, last=xy.copy())
        k.pos = xy.copy()


class Tracker:
    """Global assignment with explicit track states and ambiguity handling."""

    def __init__(self, p: dict):
        self.p, self.tracks, self.next_id = p, [], 1
        self.model = RestBurst(p)

    def _new(self, t, det):
        k = Track(self.next_id, t, det)
        self.model.start(k)
        self.next_id += 1
        self.tracks.append(k)
        return k

    def _costs(self, dets: np.ndarray, t: float) -> np.ndarray:
        """Motion cost; BIG outside the speed gate or above `miss_cost`."""
        p, C = self.p, np.full((len(self.tracks), len(dets)), BIG)
        if len(dets):
            for i, k in enumerate(self.tracks):
                gap = t - k.seen
                gate = min(p["gate_floor"] + p["max_speed_per_s"] * gap, p["gate_cap"])
                c = self.model.cost(k, dets[:, :2], gap)
                inside = np.hypot(*(dets[:, :2] - k.pos).T) <= gate
                C[i] = np.where(inside & (c < p["miss_cost"]), c, BIG)
        return C

    def _assign(self, C: np.ndarray):
        """Minimum total cost, where leaving a track unmatched costs `miss_cost`."""
        n, m = C.shape
        if not n:
            return []
        A = np.full((n, m + n), BIG)
        A[:, :m] = C
        A[np.arange(n), m + np.arange(n)] = self.p["miss_cost"]
        r, c = linear_sum_assignment(A)
        return [(i, j) for i, j in zip(r, c) if j < m and C[i, j] < BIG]

    def _margins(self, C: np.ndarray, pairs) -> dict:
        """For each match: extra cost of the cheapest rival explanation, and the rival track (or -1).

        Rivals: swapping detections with another matched track, or an unmatched track owning it.
        """
        got = dict(pairs)
        out = {}
        for i, a in pairs:
            best, who = np.inf, -1
            for k in range(len(self.tracks)):
                if k == i or C[k, a] >= BIG:
                    continue
                if k in got:
                    b = got[k]
                    if C[i, b] >= BIG:
                        continue
                    delta = C[i, b] + C[k, a] - C[i, a] - C[k, b]
                else:
                    delta = C[k, a] - C[i, a]
                if delta < best:
                    best, who = delta, k
            out[i] = (float(best), who)
        return out

    # --- one frame ------------------------------------------------------------------------
    def step(self, frame: int, t: float, dets: np.ndarray) -> list[Row]:
        """`dets` rows are (x, y, heading, ...). Call once per frame, in time order."""
        p = self.p
        dets = _rows(dets)
        for k in self.tracks:
            if t <= k.t:
                raise ValueError("timestamps must increase")
            k.t = t
        C = self._costs(dets, t)
        # established tracks choose first, so a new false detection cannot take their fish
        old = [i for i, k in enumerate(self.tracks) if k.state != TENTATIVE]
        new = [i for i, k in enumerate(self.tracks) if k.state == TENTATIVE]
        pairs = [(old[i], j) for i, j in self._assign(C[old])]
        left = [j for j in range(len(dets)) if j not in {b for _, b in pairs}]
        margins = self._margins(C, pairs)
        if new and left:
            pairs += [(new[i], left[j]) for i, j in self._assign(C[np.ix_(new, left)])]

        got, flags, blocked = dict(pairs), {}, set()
        for i, (mg, who) in margins.items():
            if mg >= p["ambiguity_margin"]:
                continue
            flags.setdefault(i, set()).add("ambiguous")
            flags.setdefault(who, set()).add("ambiguous")
            # reappearing after a gap with an equally good rival: refuse to guess, start a new track
            if p["fragment_on_ambiguity"] and self.tracks[i].state == MISSING:
                blocked.add(i)
        for i in blocked:
            got.pop(i)

        rows = []
        for i, k in enumerate(self.tracks):
            j = got.get(i, -1)
            if j >= 0:
                self.model.update(k, dets[j, :2], t - k.seen)
                k.heading, k.seen, k.hits = dets[j, 2], t, k.hits + 1
                if k.state == MISSING or (k.state == TENTATIVE and k.hits >= p["confirm_hits"]):
                    k.state = CONFIRMED
            elif i in blocked:
                k.state = TERMINATED
            elif k.state == TENTATIVE:
                if t - k.seen > p["tentative_missing_s"]:
                    k.state = TERMINATED
            else:
                k.state = MISSING if t - k.seen <= p["max_missing_s"] else TERMINATED
            mg = margins.get(i, (np.inf, -1))[0] if j >= 0 else np.inf
            rows.append(Row(frame, t, k.id, k.state, *k.pos, k.heading, j,
                            float(C[i, j]) if j >= 0 else np.nan, mg, flags.get(i, set())))
        self._mark_overlaps(rows)
        used = set(got.values())
        for j in range(len(dets)):
            if j not in used:
                k = self._new(t, dets[j])
                rows.append(Row(frame, t, k.id, k.state, *k.pos, k.heading, j))
        self.tracks = [k for k in self.tracks if k.state != TERMINATED]
        return rows

    def _mark_overlaps(self, rows):
        live = [r for r in rows if r.state in (CONFIRMED, MISSING)]
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                if np.hypot(a.x - b.x, a.y - b.y) < self.p["overlap"]:
                    a.flags.add("overlap"), b.flags.add("overlap")
        for r in live:
            if r.state == MISSING:
                r.flags.add("missing")


class NearestNeighbour:
    """Baseline: each track in turn takes the nearest free detection within a fixed distance."""

    def __init__(self, p: dict):
        self.p, self.tracks, self.next_id = p, [], 1

    def step(self, frame: int, t: float, dets: np.ndarray) -> list[Row]:
        dets = _rows(dets)
        free, rows = set(range(len(dets))), []
        for k in self.tracks:
            j, dist = -1, np.inf
            for q in free:
                e = np.hypot(*(dets[q, :2] - k.pos))
                if e <= self.p["max_step"] and e < dist:
                    j, dist = q, e
            if j >= 0:
                free.discard(j)
                k.pos, k.heading, k.seen = dets[j, :2].copy(), dets[j, 2], t
                k.hits += 1
                if k.hits >= self.p["confirm_hits"]:
                    k.state = CONFIRMED
            elif k.state == TENTATIVE or t - k.seen > self.p["max_missing_s"]:
                k.state = TERMINATED
            else:
                k.state = MISSING
            rows.append(Row(frame, t, k.id, k.state, *k.pos, k.heading, j, dist if j >= 0 else np.nan))
        for j in sorted(free):
            k = Track(self.next_id, t, dets[j])
            self.next_id += 1
            self.tracks.append(k)
            rows.append(Row(frame, t, k.id, k.state, *k.pos, k.heading, j))
        self.tracks = [k for k in self.tracks if k.state != TERMINATED]
        return rows


def run(tracker, frames, times, dets) -> list[Row]:
    """Track a whole clip and keep only tracks that were confirmed at some point."""
    rows = [r for f, t, d in zip(frames, times, dets) for r in tracker.step(int(f), float(t), d)]
    good = {r.track for r in rows if r.state == CONFIRMED}
    return [r for r in rows if r.track in good and r.state != TERMINATED]
