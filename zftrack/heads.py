"""Head detector: rotated-template matching on the darkness image (top view).

Two eyes and the trunk form a rigid pattern that stays visible when bodies or tails touch,
where blob detection would merge the animals. Output per head: eye midpoint (px) and heading (rad),
heading pointing from trunk to snout, x right and y down.
Runs at half resolution. This is a head position and direction, not a pose skeleton.

The template is an input. This repository only ships one drawn in code (`synthetic.head_template`);
real footage needs a template, and settings, of its own.
"""
from __future__ import annotations
import cv2
import numpy as np
from scipy import fft

R = 14  # template radius in half-resolution pixels


def _disc() -> np.ndarray:
    y, x = np.mgrid[-R:R + 1, -R:R + 1]
    return (x * x + y * y <= R * R).astype(np.float32)


def rotate(t: np.ndarray, ang: float) -> np.ndarray:
    """Rotate a template that points along +x so that it points along `ang` (image axes)."""
    c, s = np.cos(ang), np.sin(ang)
    m = np.array([[c, -s, R - c * R + s * R], [s, c, R - s * R - c * R]], np.float32)
    return cv2.warpAffine(t, m, t.shape[::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class HeadDetector:
    def __init__(self, allowed: np.ndarray, p: dict, template: np.ndarray, raw: bool = False):
        """`allowed` is a mask of where heads may be."""
        self.p, self.raw = p, raw
        allowed = allowed.astype(np.uint8)
        ys, xs = np.nonzero(allowed)
        pad = 2 * R + 4  # context around the allowed region, so heads at its edge still match
        h, w = (v // 2 * 2 for v in allowed.shape)
        self.y0, self.x0 = max(0, (ys.min() - pad) // 2 * 2), max(0, (xs.min() - pad) // 2 * 2)
        self.y1, self.x1 = min(h, (ys.max() + pad) // 2 * 2), min(w, (xs.max() + pad) // 2 * 2)
        self.shape = ((self.y1 - self.y0) // 2, (self.x1 - self.x0) // 2)
        self.allowed = cv2.resize(allowed[self.y0:self.y1, self.x0:self.x1], self.shape[::-1], interpolation=cv2.INTER_NEAREST)
        self.angles = np.arange(p["n_angles"]) * 2 * np.pi / p["n_angles"]
        d = _disc()
        self.fs = tuple(fft.next_fast_len(s + 2 * R, real=True) for s in self.shape)
        ker = []
        for a in self.angles:
            k = rotate(template, a)
            k = (k - (k * d).sum() / d.sum()) * d
            ker.append(k / np.sqrt((k * k).sum()))
        self.kf = np.conj(fft.rfft2(np.stack(ker).astype(np.float32), self.fs))
        self.df, self.dn = np.conj(fft.rfft2(d, self.fs)), float(d.sum())

    def response(self, dark: np.ndarray):
        im = cv2.resize(dark[self.y0:self.y1, self.x0:self.x1], self.shape[::-1], interpolation=cv2.INTER_AREA)
        im = cv2.copyMakeBorder(im, R, R, R, R, cv2.BORDER_CONSTANT)
        F = fft.rfft2(im, self.fs)
        h, w = self.shape
        num = fft.irfft2(F[None] * self.kf, self.fs)[:, :h, :w]
        s1 = fft.irfft2(F * self.df, self.fs)[:h, :w]
        s2 = fft.irfft2(fft.rfft2(im * im, self.fs) * self.df, self.fs)[:h, :w]
        sd = np.sqrt(np.maximum(s2 - s1 * s1 / self.dn, 0) + self.p["contrast_floor"] ** 2 * self.dn)
        k = num.argmax(0)
        return np.take_along_axis(num, k[None], 0)[0] / sd, k, im[R:-R, R:-R]

    def __call__(self, dark: np.ndarray) -> np.ndarray:
        """Return rows (x, y, heading, score), best first."""
        r, k, im = self.response(dark)
        p = self.p
        q = int(round(p["nms_px"] / 2))
        peak = cv2.dilate(r.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2))
        eye = cv2.dilate(im, np.ones((9, 9), np.uint8))  # darkest point near the eye midpoint
        ok = (r >= peak - 1e-7) & (r > p["min_score"]) & (self.allowed > 0) & (eye > p["min_eye"])
        out = []
        for y, x in zip(*np.nonzero(ok)):
            dx = dy = 0.0
            if 0 < y < r.shape[0] - 1 and 0 < x < r.shape[1] - 1:  # parabola through neighbours
                a, b, c = r[y, x - 1], r[y, x], r[y, x + 1]
                dx = float(np.clip(.5 * (a - c) / min(a - 2 * b + c, -1e-6), -.5, .5))
                a, c = r[y - 1, x], r[y + 1, x]
                dy = float(np.clip(.5 * (a - c) / min(a - 2 * b + c, -1e-6), -.5, .5))
            out.append((self.x0 + 2 * (x + dx) + .5, self.y0 + 2 * (y + dy) + .5, self.angles[k[y, x]], r[y, x]))
        h = np.array(sorted(out, key=lambda v: -v[3]), float).reshape(-1, 4)
        return h if self.raw else suppress_bodies(h, p)


def suppress_bodies(h: np.ndarray, p: dict) -> np.ndarray:
    """Drop weak matches lying on the body of a stronger head.

    The trunk also resembles a head, usually pointing BACKWARDS, so a reversed match is dropped up to
    `body_max`. Any other heading may be a second real fish lying there: it is dropped only below
    the lower `body_max_other`.
    """
    keep = []
    for v in h:  # best first
        ghost = False
        for u in keep:
            d = v[:2] - u[:2]
            c, s = np.cos(u[2]), np.sin(u[2])
            behind, side = -(d[0] * c + d[1] * s), abs(-d[0] * s + d[1] * c)
            if 0 < behind < p["body_len"] and side < p["body_half_width"] + .15 * behind:
                back = abs((v[2] - u[2]) % (2 * np.pi) - np.pi) < np.radians(p["reverse_deg"])
                if v[3] < min(p["body_max"] if back else p["body_max_other"], u[3]):
                    ghost = True
                    break
        if not ghost:
            keep.append(v)
    return np.array(keep, float).reshape(-1, 4)
