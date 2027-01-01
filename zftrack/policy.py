"""One flagging rule and one abstention rule that work on the output of ANY tracker.

Used for fair comparison: each tracker's own flags are removed and the same rule is applied to all,
so a difference comes from the association, not from who is allowed to say "unsure".
"""
from __future__ import annotations
import copy
from collections import defaultdict
import numpy as np


def _by_frame(rows):
    f = defaultdict(list)
    for r in rows:
        f[r.frame].append(r)
    return f


def flag(rows, radius: float):
    """Flag a track while it is not observed, or while another track is within `radius`."""
    out = [copy.copy(r) for r in rows]
    for rs in _by_frame(out).values():
        P = np.array([(r.x, r.y) for r in rs])
        D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1]) + 1e9 * np.eye(len(rs))
        for r, near in zip(rs, D.min(1) < radius):
            r.flags = {"rule"} if near or r.det < 0 else set()
    return out


def abstain(rows, radius: float):
    """Give a track a new ID when it reappears after a gap and another track was within `radius`
    of where it vanished or of where it reappears."""
    by, seen, part, out = _by_frame(rows), {}, defaultdict(int), []
    order = sorted(by)
    before = dict(zip(order[1:], order))  # previous processed frame; frames may be subsampled
    for f in order:
        for r in by[f]:
            q = seen.get(r.track)
            if r.det >= 0:
                if q is not None and q.frame != before[f] and radius > 0:
                    rivals = [(o.x, o.y) for g in (q.frame, f) for o in by[g] if o.track != r.track]
                    ends = np.array([(q.x, q.y), (r.x, r.y)])
                    if rivals and np.hypot(*(np.array(rivals)[:, None] - ends[None]).reshape(-1, 2).T).min() < radius:
                        part[r.track] += 1
                seen[r.track] = r
            n = copy.copy(r)
            n.track = r.track * 10000 + part[r.track]
            out.append(n)
    return out
