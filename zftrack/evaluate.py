"""Compare trackers on artificial scenes, where positions and identities are known exactly.

Every tracker gets the same detections and the same scoring. Settings were chosen on TUNE scenes (see tune.py);
reported numbers use TEST scenes, which come from the same generator but other random seeds.
"""
from __future__ import annotations
import os
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from . import metrics, policy, runs, synthetic
from .heads import R, HeadDetector
from .tracker import NearestNeighbour, Tracker, run

TUNE = [(fish, seed) for fish in (3, 6) for seed in range(6)]
TEST = [(fish, seed) for fish in (3, 6) for seed in range(200, 210)]
STRIDES = {1: "every frame (50 fps)", 4: "every 4th frame (12.5 fps)"}
RADII = (0, 20, 40, 60, 90, 130)  # pixels, for the shared abstention rule
NN, OURS, GUESS = "nearest neighbour", "this tracker", "this tracker, always guess"


def scene_detections(job, cfg=None):
    """Make one scene and detect its heads. Returns (truth, detections, fps)."""
    cv2.setNumThreads(1)
    cfg = cfg or runs.load_config()
    s = synthetic.make_scene(fish=job[0], seed=job[1])
    k = np.unique(np.linspace(0, len(s.frames) - 1, cfg["background"]["samples"]).astype(int))
    bg = runs.image.background(s.frames[k], cfg["background"]["percentile"])
    det = runs.detect(s.frames, bg, cfg, HeadDetector(np.ones_like(bg), cfg["detector"], synthetic.head_template(R)))
    return s.truth, det, s.fps


def score_scene(job) -> dict:
    """All methods on one scene, at every frame rate."""
    cfg = runs.load_config()
    truth, det, fps = scene_detections(job, cfg)
    out = {}
    for stride in STRIDES:
        f = np.arange(0, len(det), stride)
        g, d, t = truth[f], [det[i] for i in f], f / fps
        score = lambda rows: metrics.score(g, rows, f, t)
        nn = run(NearestNeighbour(cfg["nearest"]), f, t, d)
        guess = run(Tracker(dict(cfg["tracker"], fragment_on_ambiguity=False)), f, t, d)
        out[stride, "detector"] = metrics.detection(g, d)
        out[stride, NN], out[stride, GUESS] = score(nn), score(guess)
        out[stride, OURS] = score(run(Tracker(cfg["tracker"]), f, t, d))
        for r in RADII:
            out[stride, "abstain", NN, r], out[stride, "abstain", GUESS, r] = score(policy.abstain(nn, r)), score(policy.abstain(guess, r))
    return out


def paired_interval(a, b, key, draws=1000):
    """95% bootstrap interval, over scenes, of the pooled difference b - a."""
    rng = np.random.default_rng(0)
    x, y, m = (np.array([s[k] for s in v], float) for v, k in ((a, key), (b, key), (a, "fish_min")))
    i = rng.integers(len(a), size=(draws, len(a)))
    return np.percentile((y[i].sum(1) - x[i].sum(1)) / m[i].sum(1), [2.5, 97.5])


def compare(jobs=TEST, workers=None) -> dict:
    with ProcessPoolExecutor(workers or min(8, os.cpu_count() or 1)) as ex:
        S = list(ex.map(score_scene, jobs))
    out = {}
    for stride, name in STRIDES.items():
        pick = lambda *k: [s[(stride, *k)] for s in S]
        out[name] = dict(detector=metrics.pool_detection(pick("detector")), methods={m: metrics.pool(pick(m)) for m in (NN, OURS, GUESS)},
                         interval={m: {k: paired_interval(pick(NN), pick(m), k).round(2).tolist() for k in ("idsw", "transfers", "breaks")} for m in (OURS, GUESS)},
                         shared_rule={m: [dict(radius=r, **metrics.pool(pick("abstain", m, r))) for r in RADII] for m in (NN, GUESS)})
    return out


def report(res: dict, jobs=TEST) -> str:
    """Markdown tables. The rates are per fish-minute."""
    pc = lambda v: "-" if v is None else f"{v:.0%}"
    md = ["# Artificial demo results", "", "**Software demonstration on shapes drawn in code. Not biological validation.**", "",
          f"{len(jobs)} test scenes of 10 s with {' or '.join(str(k) for k in sorted({j[0] for j in jobs}))} animals. Rates are per fish-minute; lower is better for the first four columns."]
    for name, r in res.items():
        d = r["detector"]
        md += ["", f"## {name[0].upper() + name[1:]}", "", f"Shared detector: recall {d['recall']:.1%}, precision {d['precision']:.1%}. {r['methods'][NN]['fish_min']} fish-minutes.", "",
               "| Method | All ID changes | Moves to another animal | ... of these unflagged | Breaks | Coverage | IDF1 | Time to review |", "|---|---|---|---|---|---|---|---|"]
        for m, q in r["methods"].items():
            md.append(f"| {m} | {q['idsw_per_fish_min']:.1f} | {q['transfers_per_fish_min']:.1f} | {q['unflagged_transfers_per_fish_min']:.1f} | {q['breaks_per_fish_min']:.1f} | {q['coverage']:.1%} | {q['idf1']:.3f} | {pc(q['review_share'])} |")
        iv = lambda m, k: "{:+.1f} to {:+.1f}".format(*r["interval"][m][k])
        md += ["", "Difference from nearest neighbour, 95% bootstrap over scenes:", ""]
        md += [f"- {m}: all ID changes {iv(m, 'idsw')}, moves to another animal {iv(m, 'transfers')}, breaks {iv(m, 'breaks')}" for m in (OURS, GUESS)]
        md += ["", "The same abstention rule on both trackers (start a new ID after a gap if another animal was within the radius):", "",
               "| Radius (px) | Breaks: nearest / this | Moves: nearest / this | All ID changes: nearest / this |", "|---|---|---|---|"]
        for a, b in zip(r["shared_rule"][NN], r["shared_rule"][GUESS]):
            md.append(f"| {a['radius']} | " + " | ".join(f"{a[k]:.1f} / {b[k]:.1f}" for k in ("breaks_per_fish_min", "transfers_per_fish_min", "idsw_per_fish_min")) + " |")
    return "\n".join(md) + "\n"
