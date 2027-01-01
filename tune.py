"""Choose settings on the artificial TUNE scenes only, and print the grids. config.json holds the chosen values.

Detector: best F1. Both trackers: fewest ID changes, summed over both frame rates, among settings that
keep coverage at 95% or more. (Waiting longer to confirm a track lowers ID changes simply by reporting less.)
Settings are searched one group at a time, with the others at their config.json values. `ambiguity_margin` is
the exception: 0 gives the fewest ID changes but switches uncertainty handling off, so 1.0 was set by hand.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import os
import numpy as np
from zftrack import evaluate, metrics, runs
from zftrack.tracker import NearestNeighbour, Tracker, run

CFG = runs.load_config()


def grid(section, **values):
    return [dict(CFG[section], **dict(zip(values, v))) for v in product(*values.values())]


def detector_grid(key, values, section="detector"):
    return [dict(CFG, **{section: dict(CFG[section], **{key: v})}) for v in values]


DETECTOR = {("n_angles", "detector"): (16, 24, 32), ("min_eye", "detector"): (.4, .5, .6, .7), ("contrast_floor", "detector"): (.04, .05, .06),
            ("reverse_deg", "detector"): (20, 30, 40), ("min_score", "detector"): (.55, .6, .65), ("percentile", "background"): (75, 80, 85, 90)}
NEAREST = [grid("nearest", max_step=(40, 60, 90), confirm_hits=(4, 6, 8, 10))]
OURS = [grid("tracker", noise=(.7, 1.0, 1.5), spread_per_s=(4, 8, 15, 30), miss_cost=(8, 10, 12)), grid("tracker", glide_tau_s=(.08, .12, .16, .2), tail=(.9, 1.0, 1.1)),
        grid("tracker", confirm_hits=(4, 6, 8, 10), tentative_missing_s=(.05, .08)), grid("tracker", ambiguity_margin=(0, .5, 1.0, 1.5))]


def detector_score(job):
    cfg, scene = job
    truth, det, _ = evaluate.scene_detections(scene, cfg)
    return metrics.detection(truth[::5], det[::5])


def total(job):
    cls, p, clips = job
    S = []
    for truth, det, fps in clips:
        for stride in evaluate.STRIDES:
            f = np.arange(0, len(det), stride)
            S.append(metrics.score(truth[f], run(cls(p), f, f / fps, [det[i] for i in f]), f, f / fps))
    return metrics.pool(S)


def changed(p, group):
    return {k: p[k] for k in p if len({str(q[k]) for q in group}) > 1}


if __name__ == "__main__":
    with ProcessPoolExecutor(min(20, os.cpu_count() or 1)) as ex:
        scenes = evaluate.TUNE[::3]  # detection is the slow part, so the detector grid uses 4 scenes
        tests = [(key, v, c) for (key, section), values in DETECTOR.items() for v, c in zip(values, detector_grid(key, values, section))]
        res = list(ex.map(detector_score, [(c, x) for _, _, c in tests for x in scenes]))
        print("detector: recall, precision, F1")
        for i, (key, v, _) in enumerate(tests):
            q = metrics.pool_detection(res[i * len(scenes):(i + 1) * len(scenes)])
            print("  ", {key: v}, q["recall"], q["precision"], round(2 * q["recall"] * q["precision"] / (q["recall"] + q["precision"]), 4))
        clips = list(ex.map(evaluate.scene_detections, evaluate.TUNE))
        for name, cls, groups in (("nearest neighbour", NearestNeighbour, NEAREST), ("this tracker", Tracker, OURS)):
            for g in groups:
                print(f"\n{name}: ID changes, moves, breaks, IDF1, unflagged moves, review share, coverage")
                for q, p in sorted(zip(ex.map(total, [(cls, p, clips) for p in g]), g), key=lambda r: (r[0]["coverage"] < .95, r[0]["idsw"]))[:5]:
                    print("  ", changed(p, g), q["idsw"], q["transfers"], q["breaks"], q["idf1"], q["unflagged_transfers"], q["review_share"], q["coverage"])
