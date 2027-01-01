"""Turn a dark-animal-on-bright-background frame into a contrast image."""
from __future__ import annotations
import cv2
import numpy as np


def background(frames: np.ndarray, percentile: float) -> np.ndarray:
    """Bright percentile over time, which looks past dark animals.

    Limit: an animal covering a pixel in more than about `percentile`% of the frames becomes background.
    """
    k = int(round((len(frames) - 1) * percentile / 100))
    return np.partition(frames, k, axis=0)[k]


def darkness(frame: np.ndarray, bg: np.ndarray, blur: float) -> np.ndarray:
    """Fraction of background light blocked (0 to 1), so bright and dim areas are comparable."""
    d = cv2.subtract(bg, frame).astype(np.float32) / np.maximum(bg, 30).astype(np.float32)
    return cv2.GaussianBlur(d, (0, 0), blur)
