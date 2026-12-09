"""Camera calibration from broadcast frames.

This module turns detected pitch-marking keypoints into image<->pitch
correspondences. All functions take/return float64 numpy arrays; nothing here
prints (use logging if diagnostics are ever needed).
"""

import numpy as np

from pipeline.pitch import VERTICES_M
from pipeline.types import Keypoints

__all__ = [
    "KP_CONF_THRESHOLD",
    "MIN_POINTS",
    "RANSAC_THRESH_PX",
    "MIN_SPREAD_RATIO",
    "MIN_HULL_AREA_FRAC",
    "MAX_NORM_COND",
    "MAX_REPROJ_PX",
    "HIST_CORR_CUT",
    "REPROJ_SPIKE_FACTOR",
    "REPROJ_SPIKE_MIN_PX",
    "SMOOTH_ALPHA",
    "has_min_points",
    "select_correspondences",
]

# --- calibration thresholds (provisional; define all of them now) ----------
KP_CONF_THRESHOLD = 0.5
MIN_POINTS = 4
RANSAC_THRESH_PX = 5.0
MIN_SPREAD_RATIO = 0.05
MIN_HULL_AREA_FRAC = 0.01
MAX_NORM_COND = 1e7
MAX_REPROJ_PX = 8.0
HIST_CORR_CUT = 0.5
REPROJ_SPIKE_FACTOR = 3.0
REPROJ_SPIKE_MIN_PX = 10.0
SMOOTH_ALPHA = 0.6


def select_correspondences(
    kps: Keypoints, conf_thr: float = KP_CONF_THRESHOLD
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select valid image<->pitch correspondences from detected keypoints.

    A keypoint is kept when its confidence is ``>= conf_thr`` and both of its
    pixel coordinates are finite.

    Args:
        kps: detected pitch-marking keypoints; ``kps.xy`` is (32,2) pixels and
            ``kps.conf`` is (32,).
        conf_thr: minimum confidence (inclusive) for a keypoint to be kept.

    Returns:
        ``(img_pts, pitch_pts, mask)`` where ``mask`` is a (32,) bool array
        (True where kept), ``img_pts = kps.xy[mask]`` and
        ``pitch_pts = VERTICES_M[mask]``. Both point arrays are (K,2) float64;
        K may be 0. Row j of each point array comes from the same keypoint
        index, so the correspondence is preserved.
    """
    xy = np.asarray(kps.xy, dtype=np.float64)
    conf = np.asarray(kps.conf, dtype=np.float64)
    finite = np.all(np.isfinite(xy), axis=1)
    mask = (conf >= conf_thr) & finite
    img_pts = xy[mask]
    pitch_pts = np.asarray(VERTICES_M, dtype=np.float64)[mask]
    return img_pts, pitch_pts, mask


def has_min_points(mask: np.ndarray) -> bool:
    """Return True iff the number of selected points is at least MIN_POINTS."""
    return bool(np.asarray(mask).sum() >= MIN_POINTS)
