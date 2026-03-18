from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from ._deps import require_cv2


@dataclass(frozen=True)
class DetectorConfig:
    min_area: float = 600.0
    ar_min: float = 2.0
    ar_max: float = 8.0
    canny1: int = 100
    canny2: int = 200


@dataclass(frozen=True)
class WarpConfig:
    width: int = 450
    height: int = 140


def find_plate_candidates(frame, config: DetectorConfig = DetectorConfig()):
    cv2 = require_cv2()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, config.canny1, config.canny2)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < config.min_area:
            continue

        rect = cv2.minAreaRect(cnt)
        (_, _), (w, h), _ = rect
        if w <= 0 or h <= 0:
            continue

        ar = max(w, h) / max(1.0, min(w, h))
        if config.ar_min <= ar <= config.ar_max:
            candidates.append(rect)

    return candidates


def choose_largest_rect(rects):
    if not rects:
        return None
    return max(rects, key=lambda r: r[1][0] * r[1][1])


def order_points(pts: Sequence[Sequence[float]]) -> np.ndarray:
    pts_arr = np.array(pts, dtype=np.float32)
    s = pts_arr.sum(axis=1)
    diff = np.diff(pts_arr, axis=1)

    top_left = pts_arr[np.argmin(s)]
    bottom_right = pts_arr[np.argmax(s)]
    top_right = pts_arr[np.argmin(diff)]
    bottom_left = pts_arr[np.argmax(diff)]

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def warp_plate(frame, rect, config: WarpConfig = WarpConfig()):
    cv2 = require_cv2()
    box = cv2.boxPoints(rect)
    src = order_points(box)

    w_out, h_out = int(config.width), int(config.height)
    dst = np.array(
        [[0, 0], [w_out - 1, 0], [w_out - 1, h_out - 1], [0, h_out - 1]],
        dtype=np.float32,
    )

    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, M, (w_out, h_out))


def draw_rect(vis, rect, color=(0, 255, 0), thickness: int = 2):
    cv2 = require_cv2()
    box = cv2.boxPoints(rect).astype(int)
    cv2.polylines(vis, [box], True, color, thickness)
    return box

