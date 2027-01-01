"""Detection and tracking of a clip, with restartable, atomic outputs.

<out>/<id>/ holds detections.csv, tracks.csv and meta.json. The id contains a hash of the input, settings
and code, so a change never overwrites an old result. Detections are saved chunk by chunk in a `.partial`
folder; after an interruption, finished chunks are reused. The final folder appears only when complete.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
import cv2
import numpy as np
from . import image, synthetic
from .heads import R, HeadDetector
from .tracker import NearestNeighbour, Row, Tracker, run

HERE = Path(__file__).resolve().parent
CHUNK_S = 2.0
METHODS = {"tracker": Tracker, "nearest": NearestNeighbour}
RESULT_FILES = ("detections.csv", "tracks.csv", "meta.json")


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or HERE / "config.json").read_text())


class Source:
    """Grey frames from a .npy array (frames, height, width) or any video OpenCV can read."""

    def __init__(self, path: Path, fps: float | None = None):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.array = np.load(self.path, mmap_mode="r") if self.path.suffix == ".npy" else None
        side = self.path.with_name("scene.json")
        if self.array is not None:
            if self.array.ndim != 3 or self.array.dtype != np.uint8:
                raise ValueError("expected a uint8 array of shape (frames, height, width)")
            self.n = len(self.array)
            self.fps = fps or (json.loads(side.read_text())["fps"] if side.exists() else None)
        else:
            c = cv2.VideoCapture(str(self.path))
            if not c.isOpened():
                raise ValueError(f"cannot read {self.path}")
            self.n, self.fps = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), fps or c.get(cv2.CAP_PROP_FPS)
            c.release()
        if not self.fps or self.fps <= 0:
            raise ValueError("frame rate unknown: pass --fps")
        self._cap, self._pos = None, 0

    def read(self, indices) -> np.ndarray:
        """Frames at increasing indices. Videos are read in order, because seeking can be off by a few frames."""
        indices = [int(i) for i in indices]
        if self.array is not None:
            return np.asarray(self.array[indices])
        out = []
        for i in indices:
            if self._cap is None or self._pos > i:
                self._cap, self._pos = cv2.VideoCapture(str(self.path)), 0
            while self._pos < i and self._cap.grab():
                self._pos += 1
            ok, im = self._cap.read()
            if not ok or self._pos != i:
                raise IOError(f"could not read frame {i} of {self.path.name}; try a shorter --seconds")
            self._pos += 1
            out.append(im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        return np.stack(out)

    def fingerprint(self) -> str:
        h = hashlib.sha256(str(self.path.stat().st_size).encode())
        with open(self.path, "rb") as f:
            while block := f.read(1 << 22):
                h.update(block)
        return h.hexdigest()


def code_hash() -> str:
    h = hashlib.sha256()
    for f in sorted(HERE.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:12]


def run_id(src: Source, lo: int, hi: int, method: str, cfg: dict, template: np.ndarray) -> str:
    key = [src.fingerprint(), src.fps, lo, hi, method, cfg, code_hash(), hashlib.sha256(template.tobytes()).hexdigest()]
    return f"{src.path.stem}_{lo}-{hi}_{method}_{hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:8]}"


def estimate_background(src: Source, cfg: dict) -> np.ndarray:
    k = np.unique(np.linspace(0, src.n - 1, cfg["background"]["samples"]).astype(int))
    return image.background(src.read(k), cfg["background"]["percentile"])


def detect(frames, bg, cfg, detector) -> list[np.ndarray]:
    """Rows (x, y, heading, score) for every frame."""
    return [detector(image.darkness(f, bg, cfg["blur"])) for f in frames]


def _save(path: Path, a: np.ndarray):
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, a)
    os.replace(tmp, path)  # a chunk is either complete or absent


def _detect_chunk(src, lo, hi, bg, cfg, detector, path: Path):
    if path.exists():
        return np.load(path), True
    a = np.array([(lo + i, *d) for i, h in enumerate(detect(src.read(range(lo, hi)), bg, cfg, detector)) for d in h], float).reshape(-1, 5)
    _save(path, a)
    return a, False


def _write_csv(path: Path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def process(path: Path, out: Path, method: str = "tracker", fps: float | None = None, start: float = 0, seconds: float | None = None,
            cfg: dict | None = None, template: np.ndarray | None = None) -> Path:
    src, cfg = Source(path, fps), cfg or load_config()
    template = synthetic.head_template(R) if template is None else template
    lo = round(start * src.fps)
    hi = src.n if seconds is None else min(src.n, round((start + seconds) * src.fps))
    if hi <= lo:
        raise ValueError("empty time range")
    final = Path(out) / run_id(src, lo, hi, method, cfg, template)
    if (final / "meta.json").exists():
        return final  # same input, settings and code: nothing to redo
    work = final.with_name(final.name + ".partial")
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if (work / "background.npy").exists():
        bg = np.load(work / "background.npy")
    else:
        bg = estimate_background(src, cfg)
        _save(work / "background.npy", bg)
    detector = HeadDetector(np.ones_like(bg), cfg["detector"], template)
    step, parts, reused = max(1, round(CHUNK_S * src.fps)), [], 0
    for a in range(lo, hi, step):
        d, old = _detect_chunk(src, a, min(a + step, hi), bg, cfg, detector, work / f"det_{a:07d}.npy")
        parts.append(d)
        reused += old
    det = np.concatenate(parts)
    t1 = time.perf_counter()
    frames = np.arange(lo, hi)
    rows = run(METHODS[method](cfg[method]), frames, frames / src.fps, [det[det[:, 0] == f][:, 1:] for f in frames])
    t2 = time.perf_counter()
    _write_csv(work / "detections.csv", ["frame", "time_s", "x", "y", "heading_rad", "score"],
               [(int(r[0]), f"{r[0] / src.fps:.4f}", *(f"{v:.3f}" for v in r[1:])) for r in det])
    _write_csv(work / "tracks.csv", ["frame", "time_s", "track", "state", "observed", "x", "y", "heading_rad", "assoc_margin", "flags"],
               [(r.frame, f"{r.t:.4f}", r.track, r.state, int(r.det >= 0), f"{r.x:.3f}", f"{r.y:.3f}", f"{r.heading:.3f}",
                 f"{r.margin:.2f}" if np.isfinite(r.margin) else "", "|".join(sorted(r.flags))) for r in rows])
    meta = dict(input=src.path.name, frames=[lo, hi], fps=src.fps, method=method, config=cfg, code_sha256=code_hash(), tracks=len({r.track for r in rows}),
                chunks_reused=reused, ms_per_frame=dict(detect=round(1000 * (t1 - t0) / len(frames), 2), associate=round(1000 * (t2 - t1) / len(frames), 3)))
    (work / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    for f in work.iterdir():
        if f.name not in RESULT_FILES:
            f.unlink()
    if final.exists():
        shutil.rmtree(final)  # has no meta.json, so it cannot be a finished run
    os.replace(work, final)
    return final


def read_tracks(run_dir: Path) -> list[Row]:
    with open(Path(run_dir) / "tracks.csv") as f:
        return [Row(int(r["frame"]), float(r["time_s"]), int(r["track"]), r["state"], float(r["x"]), float(r["y"]), float(r["heading_rad"]),
                    int(r["observed"]) - 1, margin=float(r["assoc_margin"] or "inf"), flags=set(filter(None, r["flags"].split("|")))) for r in csv.DictReader(f)]
