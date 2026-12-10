import cv2
import numpy as np
import pytest

from pipeline.offside import decide_offside
from pipeline.pitch import PITCH_LENGTH_M, VERTICES_M
from pipeline.project import pitch_to_image
from pipeline.types import Keypoints, MarginEstimate
from pipeline.uncertainty import BAND_FLOOR_M, estimate_margin, tolerance_from

FRAME = np.zeros((1080, 1920, 3), np.uint8)
# Broadcast-like view of the left half (attackers attack towards x=0, so attack_dir = -1).
H_VIEW = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [60, 0], [60, 70], [0, 70]]),
    np.float32([[150, 180], [1750, 180], [2400, 1150], [-500, 1150]]),
).astype(np.float64)
PENALTY_AREA_KPS = [0, 1, 6, 7, 8, 9, 10, 11, 12]  # all at x <= 16.5 m


def keypoints(only=PENALTY_AREA_KPS) -> Keypoints:
    conf = np.where(np.isin(np.arange(32), only), 0.9, 0.1)
    return Keypoints(xy=pitch_to_image(H_VIEW, VERTICES_M), conf=conf)


def box_at(x_m: float, y_m: float, h_px: float = 60.0) -> np.ndarray:
    u, v = pitch_to_image(H_VIEW, np.array([[x_m, y_m]]))[0]
    return np.array([u - 12, v - h_px, u + 12, v])


def situation(x_attacker: float, x_second_last: float):
    """Attacker and two defenders (second-last + keeper) around x, ball far behind the play."""
    attacker = box_at(x_attacker, 30.0)
    defenders = np.stack([box_at(x_second_last, 40.0), box_at(3.0, 35.0)])
    ball = box_at(x_attacker + 25.0, 20.0, h_px=10.0)
    return attacker, defenders, ball


def run(x_att, x_def, **kw) -> MarginEstimate:
    attacker, defenders, ball = situation(x_att, x_def)
    kw.setdefault("n_samples", 150)
    kw.setdefault("body_sigma_m", 0.0)  # these tests isolate pixel noise; body extent is tested on its own
    return estimate_margin(FRAME, keypoints(kw.pop("only", PENALTY_AREA_KPS)), attacker, defenders, ball, -1,
                           PITCH_LENGTH_M, **kw)


def test_zero_noise_matches_deterministic_margin():
    est = run(14.0, 14.5, kp_sigma_px=0.0, box_sigma_px=0.0, n_samples=5)
    expected = decide_offside(np.array([14.0, 30.0]), np.array([39.0, 20.0]),
                              np.array([[14.5, 40.0], [3.0, 35.0]]), -1, PITCH_LENGTH_M).margin_m
    assert est.n_valid == 5
    assert est.mean_m == pytest.approx(expected, abs=1e-3)  # 0.5 m beyond the line
    assert est.std_m == pytest.approx(0.0, abs=1e-6)


def test_mean_is_unbiased_under_noise():
    est = run(14.0, 14.5, seed=1)
    assert est.n_valid == 150
    assert est.mean_m == pytest.approx(0.5, abs=3 * est.std_m / np.sqrt(est.n_valid) + 0.02)


def test_std_grows_with_noise():
    low = run(14.0, 14.5, kp_sigma_px=0.5, box_sigma_px=0.5, seed=2)
    high = run(14.0, 14.5, kp_sigma_px=4.0, box_sigma_px=4.0, seed=2)
    assert high.std_m > 2 * low.std_m


def test_std_grows_with_distance_from_keypoints():
    near = run(14.0, 14.5, seed=3, box_sigma_px=0.0)  # inside the penalty area the keypoints span
    far = run(52.0, 52.5, seed=3, box_sigma_px=0.0)  # extrapolated 30 m beyond the last keypoint
    assert far.std_m > 2 * near.std_m


def test_failed_calibration_gives_no_estimate():
    est = run(14.0, 14.5, only=[0, 1, 8], n_samples=10)
    assert est.n_valid == 0
    assert np.isnan(est.mean_m) and np.isnan(est.std_m)
    assert tolerance_from(est) == float("inf")


def test_missing_ball_still_estimates():
    attacker, defenders, _ = situation(14.0, 14.5)
    est = estimate_margin(FRAME, keypoints(), attacker, defenders, None, -1, PITCH_LENGTH_M, n_samples=20)
    assert est.n_valid == 20


def test_fewer_than_two_defenders_has_no_margin():
    attacker, defenders, ball = situation(14.0, 14.5)
    est = estimate_margin(FRAME, keypoints(), attacker, defenders[:1], ball, -1, PITCH_LENGTH_M, n_samples=10)
    assert est.n_valid == 0


def test_seed_makes_it_reproducible():
    assert run(14.0, 14.5, seed=7, n_samples=30) == run(14.0, 14.5, seed=7, n_samples=30)


def test_tolerance_from():
    assert tolerance_from(MarginEstimate(0.3, 0.2, 100)) == pytest.approx(0.4)
    assert tolerance_from(MarginEstimate(0.3, 0.01, 100)) == BAND_FLOOR_M
    assert tolerance_from(MarginEstimate(0.3, float("nan"), 1)) == float("inf")


def test_off_frame_landmarks_widen_the_band():
    """The same landmarks, once seen inside a wide frame and once with part of them beyond a narrower frame's edge."""
    attacker, defenders, ball = situation(14.0, 14.5)
    kps = keypoints()
    off = kps.xy[PENALTY_AREA_KPS][:, 0] >= 400  # these landmarks fall outside a 400 px wide frame
    assert 0 < off.sum() < len(PENALTY_AREA_KPS) - 3
    wide = estimate_margin(FRAME, kps, attacker, defenders, ball, -1, PITCH_LENGTH_M, n_samples=150, seed=4,
                           box_sigma_px=0.0, body_sigma_m=0.0)
    narrow = estimate_margin(FRAME[:, :400], kps, attacker, defenders, ball, -1, PITCH_LENGTH_M, n_samples=150,
                             seed=4, box_sigma_px=0.0, body_sigma_m=0.0)
    assert narrow.n_valid == wide.n_valid == 150
    assert narrow.std_m > 1.3 * wide.std_m


def test_body_extent_alone_spreads_the_margin():
    """Attacker and second-last defender each get ~0.2 m of unseen body extent: margin std ~ sqrt(2) * 0.2."""
    est = run(14.0, 14.5, kp_sigma_px=0.0, box_sigma_px=0.0, body_sigma_m=0.2, n_samples=400, seed=5)
    assert est.std_m == pytest.approx(np.sqrt(2) * 0.2, rel=0.15)
    assert est.mean_m == pytest.approx(0.5, abs=0.05)
