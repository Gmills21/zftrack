"""Detection and identity metrics against known head positions. Definitions: README, "Results on artificial scenes".

Matching (the same for every tracker): in each labelled frame, fish and observed tracks are paired
one to one within `match_dist`; an existing pairing is kept while it stays in range, the rest are
paired at least total distance. Only sustained stays (at least `hold_s`) create identity events.
"""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

LAGS = (1.0, 5.0)  # seconds, for link precision and recall


def match(truth, rows, frames, match_dist):
    by = defaultdict(list)
    for r in rows:
        if r.det >= 0:
            by[r.frame].append(r)
    prev, hist, false, n_obs = {}, [], 0, 0
    for i, f in enumerate(frames):
        rs, g = by.get(int(f), []), truth[i]
        n_obs += len(rs)
        ok = g[:, 3] > 0
        pair = {}
        if rs:
            D = np.hypot(g[:, None, 0] - np.array([r.x for r in rs]), g[:, None, 1] - np.array([r.y for r in rs]))
            near = D <= match_dist
            ids = {r.track: j for j, r in enumerate(rs)}
            for a in np.nonzero(ok)[0]:
                j = ids.get(prev.get(a))
                if j is not None and near[a, j] and j not in pair.values():
                    pair[a] = j
            fa = [a for a in np.nonzero(ok)[0] if a not in pair]
            fj = [j for j in range(len(rs)) if j not in pair.values()]
            if fa and fj:
                c = np.where(near[np.ix_(fa, fj)], D[np.ix_(fa, fj)], 1e6)
                for x, y in zip(*linear_sum_assignment(c)):
                    if c[x, y] < 1e6:
                        pair[fa[x]] = fj[y]
            hidden = near[~ok].any(0) if (~ok).any() else np.zeros(len(rs), bool)
            false += sum(1 for j in range(len(rs)) if j not in pair.values() and not hidden[j])
        for a, j in pair.items():
            prev[a] = rs[j].track
            hist.append((i, int(a), rs[j].track))
    return hist, false, n_obs


def _links(hist, times, lost, lag):
    """Pairs of matched moments `lag` seconds apart.

    precision: of pairs carrying the same track ID, the share that is the same fish (hurt by transfers)
    recall:    of pairs that are the same fish, the share carrying the same ID (hurt by any ID change)
    Starting new IDs can raise precision but always costs recall. Unresolvable pairs are left out.
    """
    fish, track = defaultdict(dict), defaultdict(dict)
    for i, a, k in hist:
        fish[i][a], track[i][k] = k, a
    same = tot_t = tot_f = 0
    for i in fish:
        j = int(np.searchsorted(times, times[i] + lag - 1e-6))
        if j >= len(times) or abs(times[j] - times[i] - lag) > .05 or j not in fish:
            continue
        gone = lost[i:j + 1].any(0)
        for a, k in fish[i].items():
            if gone[a]:
                continue
            if a in fish[j]:
                tot_f += 1
                same += fish[j][a] == k
        for k, a in track[i].items():
            if k in track[j]:
                b = track[j][k]
                if not (gone[a] and (a == b or gone[b])):
                    tot_t += 1
    return same, tot_t, tot_f


def score(truth, rows, frames, times, match_dist=12, pad_s=.25, hold_s=.1, lost=None):
    """`truth`: (n, fish, 4) of x, y, heading, visible. `lost`: (n, fish) bool, identity unresolvable."""
    times = np.asarray(times, float)
    lost = np.zeros(truth.shape[:2], bool) if lost is None else lost
    hist, false, n_obs = match(truth, rows, frames, match_dist)
    dt = float(np.median(np.diff(times)))
    seq, raw = defaultdict(list), 0  # track -> runs [fish, first index, last index, matched frames]
    for i, a, k in hist:
        q = seq[k]
        if q and q[-1][0] == a:
            q[-1][2], q[-1][3] = i, q[-1][3] + 1
        else:
            raw += bool(q)
            q.append([a, i, i, 1])
    transfers, stays, unscorable = [], [], 0
    for k, q in seq.items():
        q = [r for r in q if r[3] * dt >= hold_s - 1e-9]
        for u, v in zip(q, q[1:]):
            if u[0] != v[0]:
                gone = lost[u[2]:v[1] + 1].any(0)
                if gone[u[0]] and gone[v[0]]:
                    unscorable += 1  # the labeller could not tell these fish apart either
                else:
                    transfers.append((k, u[2], v[1], u[0], v[0]))
        stays += [(r[0], r[1], r[2], k) for r in q]
    # fish side: every change of the ID a fish carries (standard IDSW), and those to a fresh ID (break)
    changes, breaks, last, ever = [], 0, {}, defaultdict(set)
    for a, i, j, k in sorted(stays, key=lambda r: r[1]):
        if a in last and last[a][0] != k:
            if lost[last[a][1]:i + 1, a].any():
                unscorable += 1
            else:
                changes.append((k, last[a][1], i, a))
                breaks += not (ever[k] - {a})
        last[a] = (k, j)
        ever[k].add(a)
    swaps = sum(1 for n, u in enumerate(transfers) for v in transfers[n + 1:]
                if (u[3], u[4]) == (v[4], v[3]) and u[0] != v[0] and abs(times[u[2]] - times[v[2]]) <= .5)
    # flags: any flag on the track within pad_s of the event
    fl, tr = defaultdict(list), defaultdict(list)
    for r in rows:
        tr[r.track].append(r.t)
        if r.flags:
            fl[r.track].append(r.t)
    fl = {k: np.array(v) for k, v in fl.items()}
    none = np.empty(0)
    flagged = sum(bool(((fl.get(k, none) >= times[i] - pad_s) & (fl.get(k, none) <= times[j] + pad_s)).any()) for k, i, j, _, _ in transfers)
    review = 0
    for k, v in tr.items():
        if k in fl:
            v, w = np.array(v), np.sort(fl[k])
            j = np.searchsorted(w, v)
            review += int((np.minimum(np.abs(v - w[np.clip(j, 0, len(w) - 1)]), np.abs(v - w[np.clip(j - 1, 0, len(w) - 1)])) <= pad_s).sum())
    # IDF1 needs whole-clip identities, so it is undefined when the labeller lost track of a fish
    A, K = truth.shape[1], {k: n for n, k in enumerate(sorted({h[2] for h in hist}))}
    M = np.zeros((A, max(len(K), 1)))
    for _, a, k in hist:
        M[a, K[k]] += 1
    r, c = linear_sum_assignment(-M)
    n_true = float((truth[..., 3] > 0).sum())
    out = dict(fish=A, fish_min=n_true * dt / 60, n_true=n_true, n_unscorable=float((truth[..., 3] == 0).sum()), matched=len(hist),
               raw_transfers=raw, transfers=len(transfers), flagged=flagged, swaps=swaps, idsw=len(changes), breaks=breaks, unscorable_events=unscorable,
               false=false, n_obs=n_obs, id_tp=float(M[r, c].sum()), idf1_ok=not lost.any(), review=review, track_frames=sum(map(len, tr.values())),
               transfer_list=[(k, int(frames[i]), int(frames[j]), a, b) for k, i, j, a, b in transfers],
               change_list=[(k, int(frames[i]), int(frames[j]), a) for k, i, j, a in changes])
    for lag in LAGS:
        out[f"link{lag:g}"] = _links(hist, times, lost, lag)
    return out


def detection(truth, dets, match_dist=12):
    """Detector alone, no tracks: true positives, false positives, misses and total distance."""
    tp = fp = fn = 0
    err = 0.0
    for g, d in zip(truth, dets):
        ok, h = g[g[:, 3] > 0], g[g[:, 3] == 0]
        D = np.hypot(ok[:, None, 0] - d[None, :, 0], ok[:, None, 1] - d[None, :, 1])
        r, c = linear_sum_assignment(np.minimum(D, match_dist))
        hit = D[r, c] < match_dist
        free = np.setdiff1d(np.arange(len(d)), c[hit])
        # detections on a fish whose position is unknown are neither right nor wrong
        spare = int((np.hypot(h[:, None, 0] - d[None, free, 0], h[:, None, 1] - d[None, free, 1]) <= match_dist).any(0).sum()) if len(h) else 0
        tp, fp, fn, err = tp + int(hit.sum()), fp + len(free) - spare, fn + len(ok) - int(hit.sum()), err + float(D[r, c][hit].sum())
    return dict(tp=tp, fp=fp, fn=fn, err=err)


def pool_detection(S) -> dict:
    tp, fp, fn, err = (sum(s[k] for s in S) for k in ("tp", "fp", "fn", "err"))
    return dict(recall=round(tp / max(tp + fn, 1), 4), precision=round(tp / max(tp + fp, 1), 4), error_px=round(err / max(tp, 1), 2), heads=tp + fn)


def pool(S) -> dict:
    """Combine clips by summing counts, not by averaging rates."""
    s = lambda k, T=S: float(sum(x[k] for x in T))
    fm, n = s("fish_min"), s("n_true")
    I = [x for x in S if x["idf1_ok"]]
    per = lambda v: round(v / fm, 3) if fm else None
    div = lambda a, b: round(a / b, 4) if b else None
    out = dict(clips=len(S), fish_min=round(fm, 2))
    for k in ("idsw", "transfers", "swaps", "breaks", "raw_transfers", "unscorable_events"):
        out[k] = int(s(k))
    out["unflagged_transfers"] = int(s("transfers") - s("flagged"))
    for k in ("idsw", "transfers", "unflagged_transfers", "breaks"):
        out[k + "_per_fish_min"] = per(out[k])
    out.update(coverage=div(s("matched"), n), idf1=div(2 * s("id_tp", I), s("n_true", I) + s("n_obs", I)) if I else None,
               false_rate=div(s("false"), s("n_obs")), unscorable=div(s("n_unscorable"), n + s("n_unscorable")),
               flag_recall=div(s("flagged"), s("transfers")), review_share=div(s("review"), s("track_frames")))
    for lag in LAGS:
        same, t, f = (sum(x[f"link{lag:g}"][i] for x in S) for i in range(3))
        out[f"link_precision_{lag:g}s"], out[f"link_recall_{lag:g}s"] = div(same, t), div(same, f)
    return out
