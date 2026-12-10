"""Camera calibration from broadcast frames.

This module turns detected pitch-marking keypoints into image<->pitch
correspondences. All functions take/return float64 numpy arrays; nothing here
prints (use logging if diagnostics are ever needed).
"""

import logging
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.pitch import CONFIG, PITCH_LENGTH_M, PITCH_WIDTH_M, VERTICES_M
from pipeline.project import pitch_to_image
from pipeline.types import CalibStatus, Calibration, Keypoints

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
    "Calibrator",
    "calibrate_single",
    "fit_homography",
]

# --- calibration thresholds (provisional; define all of them now) ----------
KP_CONF_THRESHOLD = 0.5
MIN_POINTS = 4
RANSAC_THRESH_PX = 10.0
MIN_SPREAD_RATIO = 0.05
MIN_HULL_AREA_FRAC = 0.01
MAX_NORM_COND = 1e7
MAX_REPROJ_PX = 8.0
HIST_CORR_CUT = 0.5
REPROJ_SPIKE_FACTOR = 3.0
REPROJ_SPIKE_MIN_PX = 10.0
SMOOTH_ALPHA = 0.6
# Line check (T22): median distance from projected pitch lines to painted lines, in thousandths of the image width.
# Good calibrations on the samples: 1.0-5.5; consistent-but-wrong keypoint labellings on the user clips: 13-32.
MAX_LINE_DIST = 9.0
MIN_LINE_SAMPLES = 50  # fewer projected line points on the grass than this: the check cannot judge, so it is skipped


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


def check_point_geometry(
    img_pts: np.ndarray, image_shape: tuple[int, ...]
) -> tuple[str, ...]:
    """Flag degenerate image-point geometry for a calibration.

    Inspects the selected image points and returns the subset of the flags
    ``near_collinear`` and ``clustered`` that apply, in that order (empty
    tuple if neither applies).

    Args:
        img_pts: (K,2) image pixel points.
        image_shape: the frame's ``.shape`` -- ``(h, w)`` or ``(h, w, c)``.

    Returns:
        A tuple drawn from ``("near_collinear", "clustered")``:

        * ``near_collinear`` -- the centred points have singular-value ratio
          ``s[1] / s[0] < MIN_SPREAD_RATIO`` (or ``s[0] == 0``), i.e. they lie
          on (or near) a line.
        * ``clustered`` -- the convex-hull area of the points is a fraction
          ``< MIN_HULL_AREA_FRAC`` of the image area ``h * w``, i.e. they are
          bunched into a small region.

        If ``K < 3`` both flags are returned, since neither test is meaningful.
    """
    img_pts = np.asarray(img_pts, dtype=np.float64)
    K = img_pts.shape[0]
    if K < 3:
        return ("near_collinear", "clustered")

    h = image_shape[0]
    w = image_shape[1]

    flags: list[str] = []

    # near_collinear: singular values of the centred point matrix.
    centred = img_pts - img_pts.mean(axis=0)
    s = np.linalg.svd(centred, compute_uv=False)
    if s[0] == 0 or s[1] / s[0] < MIN_SPREAD_RATIO:
        flags.append("near_collinear")

    # clustered: convex-hull area as a fraction of the image area.
    hull = cv2.convexHull(img_pts.astype(np.float32))
    area = cv2.contourArea(hull)
    if area / (h * w) < MIN_HULL_AREA_FRAC:
        flags.append("clustered")

    return tuple(flags)


def _hartley_normalizer(pts: np.ndarray) -> np.ndarray:
    """Build a 3x3 similarity that Hartley-normalises a set of 2D points.

    The returned ``T`` translates the point centroid to the origin and scales
    so that the mean distance of the points from the origin is ``sqrt(2)``. If
    the mean distance is 0 (all points identical) the scale is 1, leaving a
    pure translation.

    Args:
        pts: (K,2) points.

    Returns:
        (3,3) float64 matrix ``T`` with ``T @ [x, y, 1]`` giving the
        normalised point.
    """
    pts = np.asarray(pts, dtype=np.float64)
    c = pts.mean(axis=0)
    mean_dist = float(np.linalg.norm(pts - c, axis=1).mean())
    scale = np.sqrt(2.0) / mean_dist if mean_dist != 0 else 1.0
    return np.array(
        [
            [scale, 0.0, -scale * c[0]],
            [0.0, scale, -scale * c[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def normalized_condition(
    H_p2i: np.ndarray, img_pts: np.ndarray, pitch_pts: np.ndarray
) -> float:
    """Condition number of a homography under Hartley point normalisation.

    Both point sets are Hartley-normalised and the homography is conjugated as
    ``Hn = T_img @ H_p2i @ inv(T_pitch)``; the (2-norm) condition number of
    ``Hn`` is returned. This is a scale/translation-invariant measure of how
    ill-conditioned the calibration is.

    Args:
        H_p2i: (3,3) pitch->image homography (``H[2,2] == 1``).
        img_pts: (K,2) image pixel points.
        pitch_pts: (K,2) pitch metre points.

    Returns:
        ``float(np.linalg.cond(Hn))``, or ``float("inf")`` if it is not finite.
    """
    T_img = _hartley_normalizer(img_pts)
    T_pitch = _hartley_normalizer(pitch_pts)
    Hn = T_img @ np.asarray(H_p2i, dtype=np.float64) @ np.linalg.inv(T_pitch)
    cond = np.linalg.cond(Hn)
    return float(cond) if np.isfinite(cond) else float("inf")


def hist_correlation(prev_frame: np.ndarray, frame: np.ndarray) -> float:
    """Correlation between the HSV hue+saturation histograms of two frames.

    Each BGR frame is converted to HSV and a 2D histogram over the hue
    (50 bins, ``[0, 180]``) and saturation (60 bins, ``[0, 256]``) channels
    is computed; both histograms are normalised and compared with
    ``cv2.HISTCMP_CORREL``.

    Args:
        prev_frame: previous BGR uint8 frame, shape ``(h, w, 3)``.
        frame: current BGR uint8 frame, shape ``(h, w, 3)``.

    Returns:
        Histogram correlation in ``[-1, 1]``: ~1 for the same scene, near
        0 or negative for very different scenes.
    """
    hsv_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2HSV)
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hist_prev = cv2.calcHist([hsv_prev], [0, 1], None, [50, 60], [0, 180, 0, 256])
    hist_frame = cv2.calcHist([hsv_frame], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist_prev, hist_prev)
    cv2.normalize(hist_frame, hist_frame)
    return float(cv2.compareHist(hist_prev, hist_frame, cv2.HISTCMP_CORREL))


def is_cut(
    prev_frame: np.ndarray | None,
    frame: np.ndarray,
    prev_H_p2i: np.ndarray | None,
    img_pts: np.ndarray,
    pitch_pts: np.ndarray,
    recent_reproj_median: float | None,
) -> bool:
    """Detect a camera cut between the previous frame and the current frame.

    A cut is declared when either the hue+saturation histogram correlation
    drops below ``HIST_CORR_CUT`` (the scene changed), or the mean
    reprojection error of the previous homography onto the current
    keypoints exceeds ``max(REPROJ_SPIKE_FACTOR * recent_reproj_median,
    REPROJ_SPIKE_MIN_PX)`` (the camera moved). When
    ``recent_reproj_median`` is ``None`` or nan, only the
    ``REPROJ_SPIKE_MIN_PX`` floor applies.

    Args:
        prev_frame: previous BGR uint8 frame, or ``None`` for the first
            frame (which is never a cut).
        frame: current BGR uint8 frame.
        prev_H_p2i: previous pitch->image homography, or ``None`` if not
            yet calibrated.
        img_pts: (K,2) current image pixel keypoints.
        pitch_pts: (K,2) corresponding pitch metre points.
        recent_reproj_median: recent median reprojection error in pixels,
            or ``None``/nan.

    Returns:
        True if a cut is detected, else False.
    """
    if prev_frame is None:
        return False
    if hist_correlation(prev_frame, frame) < HIST_CORR_CUT:
        return True
    if prev_H_p2i is not None and len(img_pts) > 0:
        img_pts = np.asarray(img_pts, dtype=np.float64)
        pitch_pts = np.asarray(pitch_pts, dtype=np.float64)
        proj = pitch_to_image(prev_H_p2i, pitch_pts)
        err = float(np.mean(np.linalg.norm(proj - img_pts, axis=1)))
        if recent_reproj_median is None or np.isnan(recent_reproj_median):
            limit = REPROJ_SPIKE_MIN_PX
        else:
            limit = max(REPROJ_SPIKE_FACTOR * float(recent_reproj_median), REPROJ_SPIKE_MIN_PX)
        if err > limit:
            return True
    return False


# --- temporal smoothing ------------------------------------------------------

# Fixed 5x3 grid of 15 pitch points (all combinations of x in
# [0, PITCH_LENGTH_M] with 5 stops and y in [0, PITCH_WIDTH_M] with 3 stops),
# shape (15,2) float64. HomographySmoother smooths the image positions of
# these points and refits the homography from them.
_SMOOTH_GRID_M: np.ndarray = np.stack(
    np.meshgrid(
        np.linspace(0.0, PITCH_LENGTH_M, 5),
        np.linspace(0.0, PITCH_WIDTH_M, 3),
        indexing="xy",
    ),
    axis=-1,
).reshape(-1, 2).astype(np.float64)


def _refit_grid_homography(state: np.ndarray) -> np.ndarray:
    """Least-squares homography mapping _SMOOTH_GRID_M to ``state``, with H[2,2] == 1."""
    H, _ = cv2.findHomography(_SMOOTH_GRID_M, state, 0)
    H = np.asarray(H, dtype=np.float64)
    return H / H[2, 2]


class HomographySmoother:
    """Temporal (EMA) smoother for pitch->image homographies.

    Instead of smoothing the 9 homography entries directly (which is not
    geometrically meaningful), the image positions of a fixed 15-point (5x3)
    pitch grid are smoothed with an exponential moving average, and the
    homography is refit from the smoothed grid on every update.

    Args:
        alpha: EMA weight of the *new* observation in ``[0, 1]``. ``1.0``
            disables smoothing (each input is returned unchanged).
    """

    def __init__(self, alpha: float = SMOOTH_ALPHA) -> None:
        self.alpha = float(alpha)
        self._state: np.ndarray | None = None

    def update(self, H_p2i: np.ndarray) -> np.ndarray:
        """Ingest one frame's homography and return the smoothed one.

        Args:
            H_p2i: (3,3) current pitch->image homography.

        Returns:
            (3,3) float64 smoothed homography, normalised so
            ``H[2, 2] == 1``. The first call after construction/``reset()``
            returns its input (up to numerical precision).
        """
        img = pitch_to_image(np.asarray(H_p2i, dtype=np.float64), _SMOOTH_GRID_M)
        if self._state is None:
            self._state = img
        else:
            self._state = self.alpha * img + (1.0 - self.alpha) * self._state
        return _refit_grid_homography(self._state)

    def reset(self) -> None:
        """Drop all history; the next ``update`` returns its input unchanged."""
        self._state = None

    @property
    def has_history(self) -> bool:
        """True after at least one ``update`` since construction/``reset()``."""
        return self._state is not None


# --- painted-line check --------------------------------------------------------


def _edge_samples(step_m: float = 0.5) -> np.ndarray:
    pts = []
    for i, j in CONFIG.edges:
        a, b = VERTICES_M[i - 1], VERTICES_M[j - 1]
        n = max(2, int(np.linalg.norm(b - a) / step_m))
        pts.append(a + (b - a) * np.linspace(0.0, 1.0, n)[:, None])
    return np.vstack(pts)


_EDGE_SAMPLES_M = _edge_samples()


def line_distance_map(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(distance in px to the nearest painted-line pixel, playing-field mask).

    Lines are thin bright unsaturated structures (white top-hat) inside the grass region; the grass mask keeps crowd and
    advertising boards out.
    """
    w = frame.shape[1]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    grass = ((hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 50)).astype(np.uint8)
    k = max(5, w // 40) | 1
    field = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    kk = max(3, w // 120) | 1
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kk, kk)))
    white = (tophat > 20) & (hsv[..., 1] < 80) & (field > 0)
    dist = cv2.distanceTransform((~white).astype(np.uint8), cv2.DIST_L2, 3)
    return dist, field


def line_distance(frame: np.ndarray, H_p2i: np.ndarray) -> float:
    """Median distance (thousandths of image width) from projected pitch lines on the grass to painted lines.

    nan when fewer than MIN_LINE_SAMPLES projected points fall on the grass (cannot judge; the check passes).
    """
    dist, field = line_distance_map(frame)
    h, w = dist.shape
    p = pitch_to_image(H_p2i, _EDGE_SAMPLES_M)
    inside = np.isfinite(p).all(axis=1) & (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    q = p[inside].astype(int)
    q = q[field[q[:, 1], q[:, 0]] > 0]
    if len(q) < MIN_LINE_SAMPLES:
        return float("nan")
    return float(np.median(dist[q[:, 1], q[:, 0]]) / w * 1000.0)


# --- orchestration -----------------------------------------------------------
logger = logging.getLogger(__name__)

REPROJ_HISTORY = 10  # OK frames used for the running reprojection median (cut detection)


@dataclass(frozen=True)
class _Fit:
    H_p2i: np.ndarray | None  # None when any check failed
    flags: tuple[str, ...]
    inlier_mask: np.ndarray  # (32,) bool
    reproj_px: float
    img_pts: np.ndarray  # selected correspondences, used by cut detection
    pitch_pts: np.ndarray


def _fit_and_check(frame: np.ndarray, keypoints: Keypoints, check_lines: bool = True) -> _Fit:
    """select -> min points -> geometry -> RANSAC fit -> conditioning -> reprojection -> painted-line check."""
    image_shape = frame.shape
    img_pts, pitch_pts, mask = select_correspondences(keypoints)
    no_inliers = np.zeros(len(mask), dtype=bool)

    def failed(*flags: str, inliers: np.ndarray = no_inliers, reproj: float = float("nan")) -> _Fit:
        return _Fit(None, flags, inliers, reproj, img_pts, pitch_pts)

    if not has_min_points(mask):
        return failed("few_points")
    geometry_flags = check_point_geometry(img_pts, image_shape)
    if geometry_flags:
        return failed(*geometry_flags)

    H_p2i, _, inliers, reproj = fit_homography(img_pts, pitch_pts)
    full_inliers = no_inliers.copy()
    full_inliers[np.flatnonzero(mask)] = inliers
    if H_p2i is None:
        return failed("ill_conditioned")
    if inliers.sum() < MIN_POINTS:
        return failed("few_points", inliers=full_inliers, reproj=reproj)
    if normalized_condition(H_p2i, img_pts[inliers], pitch_pts[inliers]) > MAX_NORM_COND:
        return failed("ill_conditioned", inliers=full_inliers, reproj=reproj)
    if reproj > MAX_REPROJ_PX:
        return failed("high_reproj", inliers=full_inliers, reproj=reproj)
    if check_lines and line_distance(frame, H_p2i) > MAX_LINE_DIST:
        return failed("line_mismatch", inliers=full_inliers, reproj=reproj)
    return _Fit(H_p2i, (), full_inliers, reproj, img_pts, pitch_pts)


def _inverse(H_p2i: np.ndarray) -> np.ndarray:
    H_i2p = np.linalg.inv(H_p2i)
    return H_i2p / H_i2p[2, 2]


def _reproj_on_inliers(H_p2i: np.ndarray, keypoints: Keypoints, inlier_mask: np.ndarray) -> float:
    if not inlier_mask.any():
        return float("nan")
    proj = pitch_to_image(H_p2i, VERTICES_M[inlier_mask])
    return float(np.linalg.norm(proj - keypoints.xy[inlier_mask], axis=1).mean())


def calibrate_single(frame: np.ndarray, keypoints: Keypoints, check_lines: bool = True) -> Calibration:
    """Stateless calibration of one frame: OK or FAILED, no history, no smoothing.

    check_lines=False skips the painted-line check (used for Monte Carlo resamples of an already-checked calibration).
    """
    fit = _fit_and_check(frame, keypoints, check_lines)
    if fit.H_p2i is None:
        return Calibration(None, None, CalibStatus.FAILED, fit.flags, keypoints, fit.inlier_mask, fit.reproj_px)
    return Calibration(
        fit.H_p2i, _inverse(fit.H_p2i), CalibStatus.OK, fit.flags, keypoints, fit.inlier_mask, fit.reproj_px
    )


class Calibrator:
    """Per-clip calibration with cut detection, EMA smoothing and last-good fallback.

    A good fit is smoothed with the previous frames (flag ``smoothed`` when history was blended in).
    A failed fit reuses the last good homography (status REUSED) unless a cut happened since,
    in which case the status is FAILED: a homography is never carried across a cut.
    """

    def __init__(self, smooth_alpha: float = SMOOTH_ALPHA):
        self._smoother = HomographySmoother(smooth_alpha)
        self.reset()

    def reset(self) -> None:
        self._smoother.reset()
        self._prev_frame: np.ndarray | None = None
        self._last_good: np.ndarray | None = None
        self._reproj_history: deque[float] = deque(maxlen=REPROJ_HISTORY)

    def calibrate(self, frame: np.ndarray, keypoints: Keypoints) -> Calibration:
        fit = _fit_and_check(frame, keypoints)
        median = float(np.median(self._reproj_history)) if self._reproj_history else None
        cut = is_cut(self._prev_frame, frame, self._last_good, fit.img_pts, fit.pitch_pts, median)
        self._prev_frame = frame
        flags = list(fit.flags)
        if cut:
            logger.info("camera cut detected; dropping calibration history")
            flags.append("cut")
            self._smoother.reset()
            self._last_good = None
            self._reproj_history.clear()

        if fit.H_p2i is not None:
            if self._smoother.has_history:
                flags.append("smoothed")
            H_p2i = self._smoother.update(fit.H_p2i)
            self._last_good = H_p2i
            self._reproj_history.append(fit.reproj_px)
            reproj = _reproj_on_inliers(H_p2i, keypoints, fit.inlier_mask)
            return Calibration(
                H_p2i, _inverse(H_p2i), CalibStatus.OK, tuple(flags), keypoints, fit.inlier_mask, reproj
            )

        if self._last_good is not None:
            return Calibration(
                self._last_good,
                _inverse(self._last_good),
                CalibStatus.REUSED,
                tuple(flags),
                keypoints,
                fit.inlier_mask,
                fit.reproj_px,
            )
        return Calibration(None, None, CalibStatus.FAILED, tuple(flags), keypoints, fit.inlier_mask, fit.reproj_px)
