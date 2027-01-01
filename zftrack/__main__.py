"""Command line. `zftrack demo` runs everything on artificial scenes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from . import evaluate, metrics, runs, synthetic

SHOWCASE = (6, 200)  # the first test scene with six animals; fixed in advance, not picked for looks


def write_scene(out: Path, fish: int, seconds: float, seed: int) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    s = synthetic.make_scene(fish=fish, seconds=seconds, seed=seed)
    np.save(out / "frames.npy", s.frames)
    np.save(out / "truth.npy", s.truth)
    (out / "scene.json").write_text(json.dumps(dict(artificial=True, fish=fish, seed=seed, fps=s.fps, truth="frame, animal, (x, y, heading, visible)")) + "\n")
    return out


def score_run(run_dir: Path, truth_file: Path) -> dict:
    m = json.loads((run_dir / "meta.json").read_text())
    lo, hi = m["frames"]
    frames = np.arange(lo, hi)
    return metrics.score(np.load(truth_file)[lo:hi], runs.read_tracks(run_dir), frames, frames / m["fps"])


def demo(out: Path, quick: bool):
    print("1/3  drawing one artificial scene and tracking it with both methods")
    scene = write_scene(out / "scene", SHOWCASE[0], 10, SHOWCASE[1])
    done = {evaluate.NN: runs.process(scene / "frames.npy", out / "runs", "nearest"), evaluate.OURS: runs.process(scene / "frames.npy", out / "runs", "tracker")}
    print("2/3  drawing the annotated animation")
    from .render import animation
    frames, truth = np.load(scene / "frames.npy"), np.load(scene / "truth.npy")
    fps = json.loads((scene / "scene.json").read_text())["fps"]
    animation(frames, np.arange(len(frames)) / fps, truth, {n: runs.read_tracks(d) for n, d in done.items()},
              {n: score_run(d, scene / "truth.npy") for n, d in done.items()}, out / "demo.gif", every=5, start=0, seconds=6)
    jobs = evaluate.TEST[::5] if quick else evaluate.TEST
    print(f"3/3  scoring both methods on {len(jobs)} artificial test scenes")
    res = evaluate.compare(jobs)
    text = evaluate.report(res, jobs)
    (out / "results.md").write_text(text)
    (out / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    print("\n" + text + f"\nWritten to {out}: demo.gif, results.md, results.json, runs/")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="zftrack", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("demo", help="make artificial scenes, track, animate and evaluate")
    p.add_argument("--out", type=Path, default=Path("demo_output")); p.add_argument("--quick", action="store_true", help="4 test scenes instead of 20")
    p = sub.add_parser("synth", help="write one artificial scene with known identities")
    p.add_argument("out", type=Path); p.add_argument("--fish", type=int, default=6); p.add_argument("--seconds", type=float, default=10); p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("track", help="detect and track a .npy stack or video; continues after an interruption")
    p.add_argument("input", type=Path); p.add_argument("--out", type=Path, default=Path("runs")); p.add_argument("--method", choices=sorted(runs.METHODS), default="tracker")
    p.add_argument("--fps", type=float, help="true frame rate; the rate stored in a video file can be wrong")
    p.add_argument("--start", type=float, default=0); p.add_argument("--seconds", type=float); p.add_argument("--config", type=Path)
    p.add_argument("--template", type=Path, help=".npy head template; the default only fits the artificial shapes")
    p = sub.add_parser("evaluate", help="score a run against known positions")
    p.add_argument("run", type=Path); p.add_argument("truth", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "demo":
            demo(a.out, a.quick)
        elif a.cmd == "synth":
            print(write_scene(a.out, a.fish, a.seconds, a.seed))
        elif a.cmd == "track":
            print(runs.process(a.input, a.out, a.method, a.fps, a.start, a.seconds, runs.load_config(a.config), np.load(a.template) if a.template else None))
        else:
            print(json.dumps(metrics.pool([score_run(a.run, a.truth)]), indent=1))
    except (ValueError, OSError) as e:
        ap.exit(2, f"zftrack: {e}\n")


if __name__ == "__main__":
    main()
