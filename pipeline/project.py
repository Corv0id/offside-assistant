"""Ground-point extraction and image<->pitch projection helpers.

All functions take/return float64 numpy arrays. Boxes are (N,4) in xyxy
pixel coordinates; points are (N,2).
"""

from collections.abc import Callable

import cv2
import numpy as np

__all__ = [
    "GROUND_POINTS",
    "bottom_center",
    "centroid",
    "image_to_pitch",
    "pitch_to_image",
    "select_player",
]


def bottom_center(boxes: np.ndarray) -> np.ndarray:
    """Return the bottom-center of each box: ((x1+x2)/2, y2).

    Args:
        boxes: (N,4) float64 array in xyxy pixel coordinates.

    Returns:
        (N,2) float64 array of points.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, boxes[:, 3]], axis=1)


def centroid(boxes: np.ndarray) -> np.ndarray:
    """Return the centroid of each box: ((x1+x2)/2, (y1+y2)/2).

    Args:
        boxes: (N,4) float64 array in xyxy pixel coordinates.

    Returns:
        (N,2) float64 array of points.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    return np.stack(
        [(boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0], axis=1
    )


GROUND_POINTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "bottom_center": bottom_center,
    "centroid": centroid,
}


def _project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to points via cv2.perspectiveTransform.

    Accepts pts of shape (N,2) or a single point of shape (2,) (returned as
    (1,2)); empty input returns an empty (0,2) float64 array.
    """
    H = np.asarray(H, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)
    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    out = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H)
    return out.reshape(-1, 2)


def image_to_pitch(H_i2p: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project image pixel points to pitch metres using H_i2p = inv(H_p2i)."""
    return _project(H_i2p, pts)


def pitch_to_image(H_p2i: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Project pitch metre points to image pixels using H_p2i."""
    return _project(H_p2i, pts)


def select_player(
    boxes: np.ndarray, click_xy: np.ndarray, max_dist_px: float = 50.0
) -> int | None:
    """Select the player box matching a click.

    If one or more boxes contain the click (inclusive edges), returns the index
    of the one with the smallest area. Otherwise returns the index of the box
    whose bottom_center is nearest to the click, if that distance is <=
    max_dist_px; else None. Empty boxes -> None.
    """
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.shape[0] == 0:
        return None
    click = np.asarray(click_xy, dtype=np.float64).reshape(2)
    inside = (
        (boxes[:, 0] <= click[0])
        & (click[0] <= boxes[:, 2])
        & (boxes[:, 1] <= click[1])
        & (click[1] <= boxes[:, 3])
    )
    if inside.any():
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        candidates = np.flatnonzero(inside)
        return int(candidates[np.argmin(areas[candidates])])
    dist = np.linalg.norm(bottom_center(boxes) - click, axis=1)
    i = int(np.argmin(dist))
    if dist[i] <= max_dist_px:
        return i
    return None
