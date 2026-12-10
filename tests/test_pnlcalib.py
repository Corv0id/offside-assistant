from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.pitch import VERTICES_M
from pipeline.pnlcalib import camera_to_homography, homography_to_keypoints

SHAPE = (1080, 1920, 3)


def broadcast_camera() -> np.ndarray:
    """A 3x4 projection in PnLCalib's convention: pitch centred at the origin, z = 0 on the grass, camera high on the
    near touchline looking at the left half."""
    f, cx, cy = 1800.0, 960.0, 540.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    pos = np.array([-15.0, 70.0, -25.0])  # 25 m up (z negative is up), behind the near touchline
    target = np.array([-30.0, 0.0, 0.0])
    z = (target - pos) / np.linalg.norm(target - pos)
    x = np.cross(z, [0.0, 0.0, -1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    return K @ np.hstack([R, (-R @ pos)[:, None]])


def test_homography_matches_the_camera_on_the_ground_plane():
    P = broadcast_camera()
    H = camera_to_homography(P)
    world = np.column_stack([VERTICES_M[:, 0] - 52.5, VERTICES_M[:, 1] - 34.0, np.zeros(32), np.ones(32)])
    direct = (P @ world.T).T
    direct = direct[:, :2] / direct[:, 2:]
    via_h = cv2.perspectiveTransform(VERTICES_M.reshape(-1, 1, 2), H).reshape(-1, 2)
    assert np.allclose(direct, via_h, atol=1e-6)
    assert H[2, 2] == pytest.approx(1.0)


def test_keypoints_keep_visible_and_near_landmarks_only():
    H = camera_to_homography(broadcast_camera())
    kps = homography_to_keypoints(H, SHAPE)
    xy = cv2.perspectiveTransform(VERTICES_M.reshape(-1, 1, 2), H).reshape(-1, 2)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < 1920) & (xy[:, 1] >= 0) & (xy[:, 1] < 1080)
    assert inside.sum() >= 6
    assert np.all(kps.conf[inside] > 0.5)
    far = (xy[:, 0] < -0.5 * 1920) | (xy[:, 0] > 1.5 * 1920) | (xy[:, 1] < -0.5 * 1080) | (xy[:, 1] > 1.5 * 1080)
    assert np.all(kps.conf[far] == 0)
    assert np.allclose(kps.xy[kps.conf > 0], xy[kps.conf > 0])


@pytest.mark.slow
def test_pnlcalib_calibrates_the_samples():
    from pipeline.calibrate import calibrate_single
    from pipeline.pnlcalib import PnLCalibDetector, available

    if not available():
        pytest.skip("PnLCalib weights not downloaded")
    det = PnLCalibDetector()
    samples = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.jpg"))
    ok = sum(calibrate_single(f := cv2.imread(str(p)), det.detect(f)).status.value == "ok" for p in samples)
    assert ok >= len(samples) - 1
