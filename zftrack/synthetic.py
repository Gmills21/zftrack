"""Artificial scenes: fish-like shapes drawn in code, with known positions and identities.

Every shape, size, speed and brightness below was made up for this demo. Nothing is measured or copied
from recordings. The scenes test the software; they say nothing about accuracy on real animals.

Each animal rests, then moves in short bursts. By design the scenes contain:
- crossings: a share of bursts is aimed straight through another animal
- sudden movements: a share of bursts is long and very fast
- occlusions: bright patches appear on top of an animal and hide it for a moment
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

# Shape in pixels, along the body axis from the midpoint between the eyes (0) backwards.
EYE_HALF_GAP, EYE_RADII = 7.0, (5.0, 3.8)
TRUNK_CENTRE, TRUNK_RADII = 17.0, (13.0, 5.5)
TAIL_START, TAIL_LENGTH = 27.0, 40.0
MARGIN = 30  # heads stay this far from the image edge

P_CROSS, P_STARTLE = .35, .10  # share of bursts aimed through another animal; share that are startles
PATCH_RADIUS, PATCH_EVERY_S = 26, 1.6


@dataclass(frozen=True)
class Scene:
    frames: np.ndarray   # (n, size, size) uint8
    truth: np.ndarray    # (n, fish, 4): x, y, heading, visible (0 while under a patch)
    fps: float
    patches: list        # (first frame, last frame, x, y)


def _ellipse(im, x, y, radii, heading, value):
    cv2.ellipse(im, (round(x * 16), round(y * 16)), (round(radii[0] * 16), round(radii[1] * 16)), np.degrees(heading), 0, 360, value, -1, cv2.LINE_AA, 4)


def draw_fish(shape, x, y, heading, scale=1.0, eye=.82, trunk=.5, bend=0.0) -> np.ndarray:
    """Share of light blocked by one animal (0 to 1), with paired eyes, a trunk and a bending tail."""
    c, s = np.cos(heading), np.sin(heading)
    at = lambda back, side: (x - scale * (back * c + side * s), y - scale * (back * s - side * c))
    im = np.zeros(shape, np.uint8)
    points, a, step = [at(TAIL_START, 0)], heading, scale * TAIL_LENGTH / 10
    for i in range(10):  # each piece of the tail bends a little more
        a += bend * (i + 1) / 10
        points.append((points[-1][0] - step * np.cos(a), points[-1][1] - step * np.sin(a)))
    for i, (p, q) in enumerate(zip(points, points[1:])):
        ends = [(round(u * 16), round(v * 16)) for u, v in (p, q)]
        cv2.line(im, *ends, int(255 * trunk * (.75 - .045 * i)), 3 if i < 5 else 2, cv2.LINE_AA, 4)
    _ellipse(im, *at(TRUNK_CENTRE, 0), [r * scale for r in TRUNK_RADII], heading, int(255 * trunk))
    for side in (-1, 1):
        _ellipse(im, *at(0, side * EYE_HALF_GAP), [r * scale for r in EYE_RADII], heading, int(255 * eye))
    return im.astype(np.float32) / 255


def head_template(radius: int) -> np.ndarray:
    """Template for the head detector: one standard animal facing +x, at half resolution."""
    n = 2 * radius + 1
    big = draw_fish((2 * n, 2 * n), 2 * radius + .5, 2 * radius + .5, 0.0)
    big = cv2.GaussianBlur(big, (0, 0), 1.4)
    return cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA)


def _new_burst(rng, a, pos, heading, size):
    """Pick the end point of a burst for animal `a`. Returns (end position, duration)."""
    others = [b for b in range(len(pos)) if b != a]
    for attempt in range(60):
        if others and rng.random() < P_CROSS:  # go through another animal and out on the far side
            d = pos[rng.choice(others)] - pos[a]
            dist, ang = np.hypot(*d) + rng.uniform(35, 70), np.arctan2(d[1], d[0]) + rng.normal(0, .08)
        else:
            startle = rng.random() < P_STARTLE
            dist = rng.uniform(110, 170) if startle else rng.uniform(12, 70)
            ang = rng.uniform(-np.pi, np.pi) if startle or attempt > 20 else heading[a] + rng.normal(0, .8)
        end = pos[a] + dist * np.array([np.cos(ang), np.sin(ang)])
        free = all(np.hypot(*(end - pos[b])) > 26 for b in others)  # do not come to rest on another head
        if free and (end > MARGIN).all() and (end < size - MARGIN).all():
            return end, .06 + dist / 1100 + rng.uniform(0, .05)
    return pos[a].copy(), .1


def _motion(rng, fish, n, fps, size):
    """Positions, headings and tail bends for every frame."""
    pos = np.empty((0, 2))
    while len(pos) < fish:  # spread out at the start
        q = rng.uniform(MARGIN, size - MARGIN, 2)
        if all(np.hypot(*(q - p)) > 45 for p in pos):
            pos = np.vstack([pos, q])
    heading = rng.uniform(-np.pi, np.pi, fish)
    wake = rng.uniform(.1, 1.0, fish)  # time of the next burst
    burst = [None] * fish
    out = np.zeros((n, fish, 4))
    for i in range(n):
        t = i / fps
        for a in range(fish):
            if burst[a] is None and t >= wake[a]:
                end, last = _new_burst(rng, a, pos, heading, size)
                d = end - pos[a]
                turn = (np.arctan2(d[1], d[0]) - heading[a] + np.pi) % (2 * np.pi) - np.pi if d.any() else 0.0
                burst[a] = (t, last, pos[a].copy(), end, heading[a], turn)
            bend = 0.0
            if burst[a] is not None:
                t0, last, p0, p1, h0, turn = burst[a]
                u = min((t - t0) / last, 1.0)
                pos[a] = p0 + (p1 - p0) * (1 - (1 - u) ** 2)  # fast start, gentle stop
                heading[a] = h0 + turn * min(u / .35, 1.0)
                bend = .32 * (1 - u) * np.sin(2 * np.pi * 18 * (t - t0))
                if u >= 1:
                    burst[a], wake[a] = None, t + .12 + rng.exponential(.55)
            out[i, a] = *pos[a], heading[a], bend
    return out


def make_scene(fish: int = 6, seconds: float = 10, fps: float = 50, size: int = 360, seed: int = 0) -> Scene:
    rng = np.random.default_rng([seed, fish])
    n = int(round(seconds * fps))
    m = _motion(rng, fish, n, fps, size)
    look = [dict(scale=rng.uniform(.9, 1.1), eye=rng.uniform(.7, .88), trunk=rng.uniform(.38, .6)) for _ in range(fish)]
    patches, t = [], rng.uniform(.8, PATCH_EVERY_S)
    while t < seconds - .8:
        i, a = int(t * fps), rng.integers(fish)
        patches.append((i, min(n - 1, i + int(rng.uniform(.15, .6) * fps)), *m[i, a, :2]))
        t += PATCH_EVERY_S * rng.uniform(.6, 1.4)
    yy, xx = np.mgrid[:size, :size]
    bg = 205 - 45 * np.hypot(xx - .45 * size, yy - .55 * size) / size  # uneven lighting
    frames = np.empty((n, size, size), np.uint8)
    truth = np.concatenate([m[..., :3], np.ones((n, fish, 1))], 2)
    for i in range(n):
        light = np.ones((size, size), np.float32)
        for a in range(fish):  # overlapping animals block light twice
            x, y, h, bend = m[i, a]
            light *= 1 - draw_fish((size, size), x, y, h, bend=bend, **look[a])
        im = cv2.GaussianBlur(light, (0, 0), 1.1) * bg
        for i0, i1, x, y in patches:
            if i0 <= i <= i1:
                cv2.circle(im, (round(x), round(y)), PATCH_RADIUS, 225.0, -1)
                truth[i, np.hypot(*(m[i, :, :2] - (x, y)).T) < PATCH_RADIUS + 5, 3] = 0
        frames[i] = np.clip(im + rng.normal(0, 2.0, im.shape), 0, 255)
    return Scene(frames, truth, float(fps), patches)
