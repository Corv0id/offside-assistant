import cv2
import numpy as np
import pytest

from pipeline import calibrate
from pipeline.calibrate import Calibrator, calibrate_single
from pipeline.pitch import VERTICES_M
from pipeline.project import pitch_to_image
from pipeline.types import CalibStatus, Keypoints

SHAPE = (1080, 1920, 3)


@pytest.fixture(autouse=True)
def no_line_check(monkeypatch):
    """These synthetic frames have no painted lines; the line check is covered in test_calibrate_lines.py."""
    monkeypatch.setattr(calibrate, "MAX_LINE_DIST", float("inf"))


def view_homography(dx: float = 0.0) -> np.ndarray:
    """Broadcast-like view of the left half; dx pans the image horizontally."""
    src = np.float32([[0, 0], [60, 0], [60, 70], [0, 70]])
    dst = np.float32([[150, 180], [1750, 180], [2400, 1150], [-500, 1150]]) + np.float32([dx, 0])
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


H_VIEW = view_homography()


def keypoints_for(H: np.ndarray, only: list[int] | None = None, noise_px: float = 0.0, seed: int = 0) -> Keypoints:
    xy = pitch_to_image(H, VERTICES_M)
    if noise_px:
        xy = xy + np.random.default_rng(seed).normal(0, noise_px, xy.shape)
    visible = (xy[:, 0] >= 0) & (xy[:, 0] < SHAPE[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < SHAPE[0])
    if only is not None:
        visible &= np.isin(np.arange(len(xy)), only)
    return Keypoints(xy=xy, conf=np.where(visible, 0.9, 0.1))


def pitch_frame(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.full(SHAPE, (40, 140, 40), np.uint8)
    return np.clip(frame + rng.integers(-10, 10, SHAPE), 0, 255).astype(np.uint8)


def crowd_frame() -> np.ndarray:
    return np.random.default_rng(99).integers(0, 255, SHAPE).astype(np.uint8)


def grid_err(H_a: np.ndarray, H_b: np.ndarray) -> float:
    pts = VERTICES_M[[0, 8, 13, 14, 30]]
    return float(np.abs(pitch_to_image(H_a, pts) - pitch_to_image(H_b, pts)).max())


# --- calibrate_single --------------------------------------------------------


def test_single_ok_recovers_view():
    kps = keypoints_for(H_VIEW)
    c = calibrate_single(pitch_frame(), kps)
    assert c.status is CalibStatus.OK
    assert c.flags == ()
    assert grid_err(c.H_p2i, H_VIEW) < 1e-2
    assert c.H_p2i[2, 2] == pytest.approx(1.0) and c.H_i2p[2, 2] == pytest.approx(1.0)
    assert np.allclose(c.H_i2p @ c.H_p2i / (c.H_i2p @ c.H_p2i)[2, 2], np.eye(3), atol=1e-8)
    assert c.reproj_error_px < 1e-2
    assert c.inlier_mask.shape == (32,)
    assert c.inlier_mask.sum() == (kps.conf >= 0.5).sum()
    assert c.keypoints is kps


def test_single_few_points():
    c = calibrate_single(pitch_frame(), keypoints_for(H_VIEW, only=[0, 1, 8]))
    assert c.status is CalibStatus.FAILED and c.flags == ("few_points",)
    assert c.H_p2i is None and c.H_i2p is None
    assert np.isnan(c.reproj_error_px)
    assert not c.inlier_mask.any()


def test_single_near_collinear():
    c = calibrate_single(pitch_frame(), keypoints_for(H_VIEW, only=[9, 10, 11, 12]))  # x = 20.15 line
    assert c.status is CalibStatus.FAILED
    assert "near_collinear" in c.flags


def test_single_clustered():
    H_far = view_homography()
    # shrink the whole view around the image centre so all visible points crowd together
    S = np.array([[0.05, 0, 912], [0, 0.05, 513], [0, 0, 1]])
    c = calibrate_single(pitch_frame(), keypoints_for(S @ H_far))
    assert c.status is CalibStatus.FAILED
    assert c.flags == ("clustered",)


def test_single_ill_conditioned(monkeypatch):
    monkeypatch.setattr(calibrate, "MAX_NORM_COND", 1.0)
    c = calibrate_single(pitch_frame(), keypoints_for(H_VIEW))
    assert c.status is CalibStatus.FAILED and c.flags == ("ill_conditioned",)
    assert c.inlier_mask.any()  # the fit happened; only the check failed


def test_single_high_reproj(monkeypatch):
    monkeypatch.setattr(calibrate, "MAX_REPROJ_PX", 0.1)
    c = calibrate_single(pitch_frame(), keypoints_for(H_VIEW, noise_px=1.0))
    assert c.status is CalibStatus.FAILED and c.flags == ("high_reproj",)
    assert c.reproj_error_px > 0.1


def test_single_outlier_keypoint_is_rejected_by_ransac():
    kps = keypoints_for(H_VIEW)
    xy = kps.xy.copy()
    xy[8] += (150.0, -90.0)
    c = calibrate_single(pitch_frame(), Keypoints(xy=xy, conf=kps.conf))
    assert c.status is CalibStatus.OK
    assert not c.inlier_mask[8] and c.inlier_mask[0]
    assert grid_err(c.H_p2i, H_VIEW) < 1e-2


# --- Calibrator (sequences) --------------------------------------------------


def test_sequence_smoothing_flag_and_lag():
    cal = Calibrator()
    first = cal.calibrate(pitch_frame(0), keypoints_for(view_homography(0)))
    assert first.status is CalibStatus.OK and first.flags == ()
    second = cal.calibrate(pitch_frame(1), keypoints_for(view_homography(5)))
    assert second.status is CalibStatus.OK and second.flags == ("smoothed",)
    # EMA with alpha=0.6: the image moved 5 px, the smoothed output moves 3 px
    shift = pitch_to_image(second.H_p2i, VERTICES_M[[8]]) - pitch_to_image(first.H_p2i, VERTICES_M[[8]])
    assert shift[0, 0] == pytest.approx(3.0, abs=1e-2)


def test_failure_reuses_last_good():
    cal = Calibrator()
    good = cal.calibrate(pitch_frame(0), keypoints_for(H_VIEW))
    bad = cal.calibrate(pitch_frame(1), keypoints_for(H_VIEW, only=[0, 1]))
    assert bad.status is CalibStatus.REUSED
    assert bad.flags == ("few_points",)
    assert np.array_equal(bad.H_p2i, good.H_p2i)
    assert np.allclose(bad.H_i2p, good.H_i2p)


def test_failure_without_history_is_failed():
    cal = Calibrator()
    c = cal.calibrate(pitch_frame(), keypoints_for(H_VIEW, only=[0, 1]))
    assert c.status is CalibStatus.FAILED and c.H_p2i is None


def test_cut_by_histogram_resets_smoothing():
    cal = Calibrator()
    cal.calibrate(pitch_frame(0), keypoints_for(view_homography(0)))
    H_other = view_homography(300)
    c = cal.calibrate(crowd_frame(), keypoints_for(H_other))
    assert c.status is CalibStatus.OK
    assert "cut" in c.flags and "smoothed" not in c.flags
    assert grid_err(c.H_p2i, H_other) < 1e-2  # no blending with the pre-cut view


def test_cut_by_reprojection_spike():
    cal = Calibrator()
    cal.calibrate(pitch_frame(0), keypoints_for(view_homography(0)))
    c = cal.calibrate(pitch_frame(1), keypoints_for(view_homography(80)))  # same colours, view jumped 80 px
    assert "cut" in c.flags and "smoothed" not in c.flags


def test_never_reuse_across_cut():
    cal = Calibrator()
    cal.calibrate(pitch_frame(0), keypoints_for(H_VIEW))
    c = cal.calibrate(crowd_frame(), keypoints_for(H_VIEW, only=[0, 1]))
    assert c.status is CalibStatus.FAILED
    assert c.H_p2i is None
    assert set(c.flags) == {"few_points", "cut"}
    # and the history stays gone: the next failure has nothing to reuse either
    c2 = cal.calibrate(crowd_frame(), keypoints_for(H_VIEW, only=[0, 1]))
    assert c2.status is CalibStatus.FAILED


def test_reset_drops_history():
    cal = Calibrator()
    cal.calibrate(pitch_frame(0), keypoints_for(H_VIEW))
    cal.reset()
    c = cal.calibrate(pitch_frame(1), keypoints_for(H_VIEW, only=[0, 1]))
    assert c.status is CalibStatus.FAILED
    c2 = cal.calibrate(pitch_frame(2), keypoints_for(H_VIEW))
    assert c2.flags == ()


def test_every_flag_is_reachable():
    """Union of the flags produced above covers the documented flag set."""
    expected = {"few_points", "near_collinear", "clustered", "ill_conditioned", "high_reproj", "cut", "smoothed"}
    seen: set[str] = set()
    seen |= set(calibrate_single(pitch_frame(), keypoints_for(H_VIEW, only=[0, 1])).flags)
    seen |= set(calibrate_single(pitch_frame(), keypoints_for(H_VIEW, only=[9, 10, 11, 12])).flags)
    S = np.array([[0.05, 0, 912], [0, 0.05, 513], [0, 0, 1]])
    seen |= set(calibrate_single(pitch_frame(), keypoints_for(S @ H_VIEW)).flags)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(calibrate, "MAX_NORM_COND", 1.0)
        seen |= set(calibrate_single(pitch_frame(), keypoints_for(H_VIEW)).flags)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(calibrate, "MAX_REPROJ_PX", 0.1)
        seen |= set(calibrate_single(pitch_frame(), keypoints_for(H_VIEW, noise_px=1.0)).flags)
    cal = Calibrator()
    cal.calibrate(pitch_frame(0), keypoints_for(H_VIEW))
    seen |= set(cal.calibrate(pitch_frame(1), keypoints_for(H_VIEW)).flags)
    seen |= set(cal.calibrate(crowd_frame(), keypoints_for(H_VIEW)).flags)
    assert seen == expected
