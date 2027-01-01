"""Annotated side-by-side animation: input, nearest neighbour, this tracker."""
from __future__ import annotations
from collections import defaultdict, deque
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

COLOURS = [(37, 99, 235), (22, 140, 70), (217, 119, 6), (147, 51, 190), (0, 140, 160), (190, 24, 93), (101, 120, 20), (120, 72, 50)]
RED, INK, WHITE = (210, 0, 0), (25, 25, 25), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HOLD_S = .7  # how long an error label stays visible


def _text(im, s, x, y, colour, size=.42, box=True):
    (w, h), _ = cv2.getTextSize(s, FONT, size, 1)
    x, y = int(np.clip(x, 2, max(2, im.shape[1] - w - 3))), int(np.clip(y, h + 3, im.shape[0] - 4))
    if box:
        cv2.rectangle(im, (x - 2, y - h - 3), (x + w + 2, y + 4), WHITE, -1)
    cv2.putText(im, s, (x, y), FONT, size, colour, 1, cv2.LINE_AA)


def _panel(frame, rows, trails, events, zoom):
    im = cv2.cvtColor(cv2.resize(frame, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
    for r in rows:
        c, p = COLOURS[(r.track - 1) % len(COLOURS)], (int(r.x * zoom), int(r.y * zoom))
        if r.det >= 0:
            trails[r.track].append(p)
        if len(trails[r.track]) > 1:
            cv2.polylines(im, [np.array(trails[r.track])], False, c, 1, cv2.LINE_AA)
        cv2.circle(im, p, 11, c, 2 if r.det >= 0 else 1, cv2.LINE_AA)
        if "ambiguous" in r.flags:
            cv2.circle(im, p, 15, RED, 1, cv2.LINE_AA)
        _text(im, f"{r.track}{'?' if 'ambiguous' in r.flags else ''}{'' if r.det >= 0 else ' lost'}", p[0] + 13, p[1] - 9, c)
    for x, y, s in events:
        _text(im, s, x * zoom - 35, y * zoom + 27, RED)
    return im


def _palette() -> Image.Image:
    """Fixed colours: greys for the scene, and each marker colour blended with grey and white for smooth edges."""
    grey = [(int(v),) * 3 for v in np.linspace(0, 255, 40)]
    mixed = [tuple(int(c * w + g * (1 - w)) for c in colour) for colour in (*COLOURS, RED) for g in (185, 255) for w in (1, .66, .33)]
    p = Image.new("P", (1, 1))
    p.putpalette([v for colour in grey + mixed for v in colour])
    return p


def _events(score, truth, frames, i, hold):
    """Labels for identity errors that happened within the last `hold` frames, placed on the affected animal."""
    out, at = [], {int(f): k for k, f in enumerate(frames)}
    moved = set()
    for k, _, f1, _, b in score["transfer_list"]:
        if 0 <= i - at[f1] < hold:
            out.append((*truth[i, b, :2], f"error: {k} moved here"))
            moved.add((k, b))
    for k, _, f1, a in score["change_list"]:
        if 0 <= i - at[f1] < hold and (k, a) not in moved:
            out.append((*truth[i, a, :2], f"error: new ID {k}"))
    return out


def animation(frames, times, truth, runs: dict, scores: dict, out: Path, every: int, start: float, seconds: float, panel: int = 300) -> Path:
    """`runs` and `scores` map a method name to its rows and its metrics.score result."""
    zoom, fps = panel / frames.shape[1], 1 / float(np.median(np.diff(times)))
    by = {m: defaultdict(list) for m in runs}
    for m, rows in runs.items():
        for r in rows:
            by[m][r.frame].append(r)
    trails = {m: defaultdict(lambda: deque(maxlen=int(.6 * fps))) for m in runs}
    pages = []
    for i in range(len(frames)):
        panels = [cv2.cvtColor(cv2.resize(frames[i], (panel, panel), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)]
        for m in runs:
            panels.append(_panel(frames[i], by[m][i], trails[m], _events(scores[m], truth, range(len(frames)), i, int(HOLD_S * fps)), zoom))
        if not start <= times[i] < start + seconds or i % every:
            continue
        head = np.full((44, 3 * panel + 16, 3), 255, np.uint8)
        for k, name in enumerate(["input: shapes drawn in code", *runs]):
            _text(head, name, 6 + k * (panel + 8), 17, INK, .5, False)
            if k:
                moved = {(c[0], c[4]) for c in scores[name]["transfer_list"]}
                past = [(c[0], c[3]) in moved for c in scores[name]["change_list"] if c[2] <= i]
                _text(head, f"ID taken from another: {sum(past)}   new ID: {len(past) - sum(past)}", 6 + k * (panel + 8), 36, INK, .42, False)
        _text(head, f"t = {times[i]:.1f} s", 6, 36, INK, .42, False)
        gap = np.full((panel, 8, 3), 255, np.uint8)
        foot = np.full((24, head.shape[1], 3), 255, np.uint8)
        _text(foot, "Artificial software demonstration, not biological validation.  Red ring and '?' = tracker is unsure.  'lost' = not detected now.", 6, 16, INK, .4, False)
        pages.append(np.vstack([head, np.hstack([panels[0], gap, panels[1], gap, panels[2]]), foot]))
    ref = _palette()  # shared and without dithering: small file, steady colours
    q = [Image.fromarray(p).quantize(palette=ref, dither=Image.Dither.NONE) for p in pages]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    q[0].save(out, save_all=True, append_images=q[1:], duration=int(round(1000 * every / fps)), loop=0, optimize=False)
    return out
