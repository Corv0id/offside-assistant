"""Camera calibration from broadcast frames.

This module turns detected pitch-marking keypoints into image<->pitch
correspondences. All functions take/return float64 numpy arrays; nothing here
prints (use logging if diagnostics are ever needed).
"""

import cv2
import numpy as np

from pipeline.pitch import VERTICES_M
from pipeline.project import pitch_to_image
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
    "fit_homography",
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


def fit_homography(
    img_pts: np.ndarray, pitch_pts: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, float]:
    """Fit a pitch->image homography with RANSAC and report inliers/reproj.

    The homography is fitted as ``H_p2i`` via
    ``cv2.findHomography(pitch_pts, img_pts, cv2.RANSAC, RANSAC_THRESH_PX)`` so
    the RANSAC threshold and the reprojection error are both in pixels.
    ``H_i2p = inv(H_p2i)``. Both are normalised so ``H[2, 2] == 1``.

    Args:
        img_pts: (K,2) image pixel points (correspondence target).
        pitch_pts: (K,2) pitch metre points (correspondence source).

    Returns:
        ``(H_p2i, H_i2p, inlier_mask, reproj_px)``. On any failure (K <
        MIN_POINTS, findHomography returns None, or a singular / non-finite /
        ~zero ``H[2,2]``) returns ``(None, None, np.zeros(K, bool), nan)``.
        ``inlier_mask`` is a (K,) bool array and ``reproj_px`` is a Python
        float (nan if there are no inliers).
    """
    img_pts = np.asarray(img_pts, dtype=np.float64)
    pitch_pts = np.asarray(pitch_pts, dtype=np.float64)
    K = img_pts.shape[0]

    def _fail() -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, float]:
        return None, None, np.zeros(K, dtype=bool), float("nan")

    if K < MIN_POINTS:
        return _fail()

    H_p2i, mask = cv2.findHomography(pitch_pts, img_pts, cv2.RANSAC, RANSAC_THRESH_PX)
    if H_p2i is None:
        return _fail()
    H_p2i = np.asarray(H_p2i, dtype=np.float64)
    if not np.all(np.isfinite(H_p2i)) or abs(H_p2i[2, 2]) < 1e-12:
        return _fail()
    H_p2i = H_p2i / H_p2i[2, 2]
    if np.linalg.matrix_rank(H_p2i) < 3:
        return _fail()

    H_i2p = np.linalg.inv(H_p2i)
    if not np.all(np.isfinite(H_i2p)) or abs(H_i2p[2, 2]) < 1e-12:
        return _fail()
    H_i2p = H_i2p / H_i2p[2, 2]

    if mask is None:
        inlier_mask = np.zeros(K, dtype=bool)
    else:
        inlier_mask = np.asarray(mask, dtype=bool).reshape(K)

    if inlier_mask.sum() == 0:
        reproj_px = float("nan")
    else:
        proj = pitch_to_image(H_p2i, pitch_pts[inlier_mask])
        diff = proj - img_pts[inlier_mask]
        reproj_px = float(np.mean(np.linalg.norm(diff, axis=1)))

    return H_p2i, H_i2p, inlier_mask, reproj_px
