from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.calibrate import calibrate_single
from pipeline.types import CalibStatus

SAMPLES = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.jpg"))
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def detectors():
    from pipeline.detect import PitchKeypointDetector, PlayerDetector

    assert SAMPLES, "run: uv run python scripts/fetch_models.py"
    return PlayerDetector(), PitchKeypointDetector()


@pytest.fixture(scope="module")
def frames():
    return [cv2.imread(str(p)) for p in SAMPLES]


def test_player_detections(detectors, frames):
    players, _ = detectors
    for frame in frames:
        det = players.detect(frame)
        n = len(det.classes)
        assert det.boxes.shape == (n, 4) and det.confidences.shape == (n,)
        assert det.boxes.dtype == np.float64
        assert set(det.classes) <= {"player", "goalkeeper", "referee", "ball"}
        assert det.classes.count("player") >= 10
        assert np.all(det.boxes[:, 2] > det.boxes[:, 0]) and np.all(det.boxes[:, 3] > det.boxes[:, 1])


def test_keypoints_shape_and_range(detectors, frames):
    _, pitch = detectors
    for frame in frames:
        kps = pitch.detect(frame)
        assert kps.xy.shape == (32, 2) and kps.conf.shape == (32,)
        assert np.all((kps.conf >= 0) & (kps.conf <= 1))


def test_samples_calibrate(detectors, frames):
    _, pitch = detectors
    for path, frame in zip(SAMPLES, frames):
        calib = calibrate_single(frame, pitch.detect(frame))
        assert calib.status is CalibStatus.OK, (path.name, calib.flags)
        assert calib.reproj_error_px < 5.0, path.name  # 1.9-4.6 px on the samples with RANSAC_THRESH_PX=10


def test_blank_frame_has_no_pitch(detectors):
    _, pitch = detectors
    kps = pitch.detect(np.zeros((720, 1280, 3), np.uint8))
    assert calibrate_single(np.zeros((720, 1280, 3), np.uint8), kps).status is CalibStatus.FAILED
