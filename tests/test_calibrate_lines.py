import cv2
import numpy as np
import pytest

from pipeline import calibrate
from pipeline.calibrate import MAX_LINE_DIST, calibrate_single, line_distance
from pipeline.pitch import CONFIG, VERTICES_M
from pipeline.project import pitch_to_image
from pipeline.types import CalibStatus, Keypoints

SHAPE = (1080, 1920, 3)
H_VIEW = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [60, 0], [60, 68], [0, 68]]),
    np.float32([[150, 180], [1750, 180], [2400, 1150], [-500, 1150]]),
).astype(np.float64)


def grass(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = np.full(SHAPE, (40, 140, 40), np.int16) + rng.integers(-8, 8, SHAPE)
    return np.clip(frame, 0, 255).astype(np.uint8)


def painted(H: np.ndarray) -> np.ndarray:
    """Grass with the pitch lines of homography H painted on it (4 px wide)."""
    frame = grass()
    for i, j in CONFIG.edges:
        a, b = pitch_to_image(H, VERTICES_M[[i - 1, j - 1]])
        cv2.line(frame, tuple(a.round().astype(int)), tuple(b.round().astype(int)), (235, 235, 235), 4)
    return frame


def keypoints_for(H: np.ndarray) -> Keypoints:
    xy = pitch_to_image(H, VERTICES_M)
    visible = (xy[:, 0] >= 0) & (xy[:, 0] < SHAPE[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < SHAPE[0])
    return Keypoints(xy=xy, conf=np.where(visible, 0.9, 0.1))


def shifted(H: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]]) @ H


def test_correct_homography_lies_on_the_lines():
    assert line_distance(painted(H_VIEW), H_VIEW) < 1.0


def test_shifted_homography_is_far_from_the_lines():
    assert line_distance(painted(H_VIEW), shifted(H_VIEW, 60, 25)) > MAX_LINE_DIST


def test_distance_grows_with_misalignment():
    frame = painted(H_VIEW)
    d = [line_distance(frame, shifted(H_VIEW, dx)) for dx in (0, 10, 30)]
    assert d[0] < d[1] < d[2]


def test_calibrate_single_ok_when_lines_agree():
    c = calibrate_single(painted(H_VIEW), keypoints_for(H_VIEW))
    assert c.status is CalibStatus.OK and "line_mismatch" not in c.flags


def test_consistent_but_wrong_keypoints_fail():
    """Keypoints consistent with one homography (tiny reprojection error) but not with the painted lines."""
    c = calibrate_single(painted(H_VIEW), keypoints_for(shifted(H_VIEW, 60, 25)))
    assert c.status is CalibStatus.FAILED
    assert c.flags == ("line_mismatch",)
    assert c.reproj_error_px < 1.0  # the failure mode reprojection error alone cannot see


def test_check_can_be_skipped():
    c = calibrate_single(painted(H_VIEW), keypoints_for(shifted(H_VIEW, 60, 25)), check_lines=False)
    assert c.status is CalibStatus.OK


def test_no_grass_means_no_judgement():
    """Without a playing field in view the check cannot judge and must not fail the calibration."""
    frame = np.full(SHAPE, 128, np.uint8)
    assert np.isnan(line_distance(frame, H_VIEW))
    assert calibrate_single(frame, keypoints_for(H_VIEW)).status is CalibStatus.OK


def test_threshold_is_a_module_constant(monkeypatch):
    monkeypatch.setattr(calibrate, "MAX_LINE_DIST", 1e9)
    assert calibrate_single(painted(H_VIEW), keypoints_for(shifted(H_VIEW, 60, 25))).status is CalibStatus.OK


def test_landmarks_outside_the_frame_are_used():
    """Corners beyond the image edge (placed by extending visible lines) still calibrate and pass the line check."""
    kps = keypoints_for(H_VIEW)
    xy = pitch_to_image(H_VIEW, VERTICES_M)
    outside = (xy[:, 0] < 0) | (xy[:, 0] >= SHAPE[1]) | (xy[:, 1] < 0) | (xy[:, 1] >= SHAPE[0])
    use = [i for i in range(32) if VERTICES_M[i, 0] <= 60]
    conf = np.where(np.isin(np.arange(32), use), 1.0, 0.0)
    assert (outside & (conf > 0)).any()  # some of the used landmarks are off-frame
    c = calibrate_single(painted(H_VIEW), Keypoints(xy=xy, conf=conf))
    assert c.status is CalibStatus.OK
    assert c.inlier_mask[outside & (conf > 0)].all()
