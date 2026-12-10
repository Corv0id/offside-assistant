"""Monte Carlo uncertainty of the offside margin, which drives the TOO_CLOSE verdict.

Each sample perturbs the pitch keypoints (pixel noise) and re-calibrates with `calibrate_single`, then
jitters every bounding box, re-projects the attacker, defenders and ball and recomputes the margin.
The spread of the margins is the measurement uncertainty for this situation: it grows when the
players are far from the keypoints the homography was fitted on, or when the fit is poorly constrained.
"""

import logging

import numpy as np

from pipeline.calibrate import calibrate_single
from pipeline.offside import decide_offside
from pipeline.project import GROUND_POINTS, image_to_pitch
from pipeline.types import Keypoints, MarginEstimate

logger = logging.getLogger(__name__)

KP_SIGMA_PX = 3.0  # keypoint noise per coordinate; ~2.8 px RANSAC-inlier residual on the samples (T10)
OFF_FRAME_SIGMA_FACTOR = 3.0  # landmarks placed outside the frame (extrapolated from visible lines) are less precise
BOX_SIGMA_PX = 2.0
# The ground point is the middle of the feet; the law uses the body part nearest the goal line (leading foot, knee,
# head). Without a pose model that offset is unknown: model it as along-pitch noise per player (stride/lean ~0.2 m).
BODY_SIGMA_M = 0.2  # bounding-box edge jitter of the player/ball detector, per coordinate
N_SAMPLES = 200
BAND_FLOOR_M = 0.10  # never call a margin decisive below 10 cm, whatever the spread says


def tolerance_from(estimate: MarginEstimate) -> float:
    """TOO_CLOSE band half-width: max(2 * std, BAND_FLOOR_M); infinite when the spread is unknown."""
    if estimate.n_valid < 2 or not np.isfinite(estimate.std_m):
        return float("inf")
    return max(2.0 * estimate.std_m, BAND_FLOOR_M)


def estimate_margin(
    frame: np.ndarray,
    keypoints: Keypoints,
    attacker_box: np.ndarray,
    defender_boxes: np.ndarray,
    ball_box: np.ndarray | None,
    attack_dir: int,
    pitch_length: float,
    *,
    ground_point: str = "bottom_center",
    kp_sigma_px: float = KP_SIGMA_PX,
    box_sigma_px: float = BOX_SIGMA_PX,
    n_samples: int = N_SAMPLES,
    seed: int = 0,
    fixed_defenders_m: np.ndarray | None = None,
    body_sigma_m: float = BODY_SIGMA_M,
) -> MarginEstimate:
    """Distribution of the offside margin (metres) under keypoint and bounding-box noise.

    Boxes are xyxy pixels: attacker (4,), defenders (M,4), ball (4,) or None. Samples whose calibration
    fails or whose decision has no margin (e.g. fewer than two defenders) are dropped; `n_valid` counts the rest.
    """
    to_ground = GROUND_POINTS[ground_point]
    rng = np.random.default_rng(seed)
    attacker_box = np.asarray(attacker_box, dtype=np.float64).reshape(1, 4)
    defender_boxes = np.asarray(defender_boxes, dtype=np.float64).reshape(-1, 4)
    ball = None if ball_box is None else np.asarray(ball_box, dtype=np.float64).reshape(1, 4)

    h, w = frame.shape[:2]
    off_frame = (keypoints.xy[:, 0] < 0) | (keypoints.xy[:, 1] < 0) | (keypoints.xy[:, 0] >= w) | (keypoints.xy[:, 1] >= h)
    kp_sigma = np.where(off_frame, kp_sigma_px * OFF_FRAME_SIGMA_FACTOR, kp_sigma_px)[:, None]

    def jitter(boxes: np.ndarray) -> np.ndarray:
        return boxes + rng.normal(0.0, box_sigma_px, boxes.shape) if box_sigma_px > 0 else boxes

    margins = []
    for _ in range(n_samples):
        xy = keypoints.xy + rng.normal(0.0, 1.0, keypoints.xy.shape) * kp_sigma if kp_sigma_px > 0 else keypoints.xy
        calib = calibrate_single(frame, Keypoints(xy=xy, conf=keypoints.conf), check_lines=False)
        if calib.H_i2p is None:
            continue
        attacker_m = image_to_pitch(calib.H_i2p, to_ground(jitter(attacker_box)))[0]
        defenders_m = image_to_pitch(calib.H_i2p, to_ground(jitter(defender_boxes)))
        if body_sigma_m > 0:  # unseen body extent, along the pitch length (the axis offside is judged on)
            attacker_m = attacker_m + (rng.normal(0.0, body_sigma_m), 0.0)
            defenders_m = defenders_m + np.column_stack([rng.normal(0.0, body_sigma_m, len(defenders_m)),
                                                         np.zeros(len(defenders_m))])
        if fixed_defenders_m is not None:  # e.g. a goalkeeper out of view, assumed on the goal line
            defenders_m = np.vstack([defenders_m, np.asarray(fixed_defenders_m, dtype=np.float64).reshape(-1, 2)])
        ball_m = None if ball is None else image_to_pitch(calib.H_i2p, to_ground(jitter(ball)))[0]
        decision = decide_offside(attacker_m, ball_m, defenders_m, attack_dir, pitch_length)
        if decision.margin_m is not None:
            margins.append(decision.margin_m)

    n_valid = len(margins)
    if n_valid < n_samples:
        logger.info("uncertainty: %d of %d samples valid", n_valid, n_samples)
    if n_valid == 0:
        return MarginEstimate(mean_m=float("nan"), std_m=float("nan"), n_valid=0)
    values = np.asarray(margins)
    std = float(values.std(ddof=1)) if n_valid > 1 else float("nan")
    return MarginEstimate(mean_m=float(values.mean()), std_m=std, n_valid=n_valid, p_beyond=float((values > 0).mean()))
