import os
from pathlib import Path

import numpy as np
import pytest

import pipeline  # noqa: F401  (sets MPS fallback env var)
from pipeline import pitch
from pipeline.device import get_device
from pipeline.types import CalibStatus, Keypoints, Verdict

ROOT = Path(__file__).resolve().parent.parent
PLAYER_WEIGHTS = ROOT / "models" / "yolo-football-player-detection.pt"
PITCH_WEIGHTS = ROOT / "models" / "yolo-football-pitch-detection.pt"
SAMPLES = sorted((ROOT / "data" / "samples").glob("*.jpg"))


def test_mps_fallback_env_set():
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "1"


def test_device_is_known():
    assert get_device() in {"mps", "cpu"}


def test_pitch_dimensions_in_metres():
    assert pitch.PITCH_LENGTH_M == pytest.approx(120.0)
    assert pitch.PITCH_WIDTH_M == pytest.approx(70.0)


def test_vertices_shape_and_bounds():
    v = pitch.VERTICES_M
    assert v.shape == (32, 2)
    assert v.dtype == np.float64
    assert v[:, 0].min() == 0.0 and v[:, 0].max() == pytest.approx(pitch.PITCH_LENGTH_M)
    assert v[:, 1].min() == 0.0 and v[:, 1].max() == pytest.approx(pitch.PITCH_WIDTH_M)


def test_types_construct():
    kp = Keypoints(xy=np.zeros((32, 2)), conf=np.ones(32))
    assert kp.xy.shape == (32, 2)
    assert CalibStatus.REUSED.value == "reused_last_good"
    assert Verdict.TOO_CLOSE in Verdict


@pytest.mark.slow
def test_models_infer_on_mps():
    from ultralytics import YOLO

    assert get_device() == "mps"
    assert PLAYER_WEIGHTS.exists() and PITCH_WEIGHTS.exists() and SAMPLES, (
        "run: uv run python scripts/fetch_models.py"
    )
    players = YOLO(str(PLAYER_WEIGHTS))
    assert set(players.names.values()) == {"player", "goalkeeper", "referee", "ball"}
    keypoints = YOLO(str(PITCH_WEIGHTS))

    frame = str(SAMPLES[0])
    det = players.predict(frame, device="mps", verbose=False)[0]
    assert len(det.boxes) > 0
    kp = keypoints.predict(frame, device="mps", verbose=False)[0]
    assert kp.keypoints.xy.shape[-2:] == (32, 2)
