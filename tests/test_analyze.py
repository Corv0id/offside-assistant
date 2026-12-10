from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.types import CalibStatus, Verdict

SAMPLES = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.jpg"))
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def detectors():
    from pipeline.analyze import Detectors

    return Detectors()


@pytest.fixture(scope="module")
def frame():
    return cv2.imread(str(SAMPLES[0]))


def centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def players(det):
    return [i for i, c in enumerate(det.classes) if c == "player"]


def test_click_on_each_player_gives_a_decision(detectors, frame):
    from pipeline.analyze import analyze_frame

    det = detectors.players.detect(frame)
    for i in players(det)[:5]:
        r = analyze_frame(frame, centre(det.boxes[i]), detectors=detectors, detections=det, n_samples=30)
        assert r.receiver_idx == i
        assert r.calibration.status is CalibStatus.OK
        assert r.decision.verdict in {Verdict.OFFSIDE, Verdict.ONSIDE, Verdict.TOO_CLOSE}
        assert r.attack_dir in (1, -1) and r.direction_basis
        assert r.team_ids[r.defender_idx].tolist() == [1 - r.team_ids[i]] * len(r.defender_idx)
        assert r.decision.second_last_defender_idx in r.defender_idx.tolist()
        assert r.tolerance_m is not None and r.tolerance_m >= 0.10
        assert r.frame_image.shape == frame.shape and r.calibration_image.shape == frame.shape
        assert r.topdown_image.ndim == 3


def test_direction_override_mirrors_depth(detectors, frame):
    from pipeline.analyze import analyze_frame

    det = detectors.players.detect(frame)
    click = centre(det.boxes[players(det)[0]])
    a = analyze_frame(frame, click, direction=+1, detectors=detectors, detections=det, n_samples=10)
    b = analyze_frame(frame, click, direction=-1, detectors=detectors, detections=det, n_samples=10)
    assert a.direction_basis == b.direction_basis == "user"
    assert a.attack_dir == 1 and b.attack_dir == -1
    assert a.decision.margin_m != pytest.approx(b.decision.margin_m)


def test_restart_not_applicable(detectors, frame):
    from pipeline.analyze import analyze_frame

    det = detectors.players.detect(frame)
    r = analyze_frame(frame, centre(det.boxes[players(det)[0]]), restart="throw_in", detectors=detectors,
                      detections=det, n_samples=5)
    assert r.decision.verdict is Verdict.NOT_APPLICABLE


def test_click_on_nothing_is_undecidable(detectors, frame):
    from pipeline.analyze import analyze_frame

    r = analyze_frame(frame, (5.0, 5.0), detectors=detectors, n_samples=5)
    assert r.decision.verdict is Verdict.UNDECIDABLE
    assert r.receiver_idx is None
    assert "no outfield player" in r.decision.reasons[0]


def test_failed_calibration_is_undecidable(detectors, frame):
    from pipeline.analyze import analyze_frame
    from pipeline.types import Keypoints

    det = detectors.players.detect(frame)
    no_pitch = Keypoints(xy=np.zeros((32, 2)), conf=np.zeros(32))
    r = analyze_frame(frame, centre(det.boxes[players(det)[0]]), keypoints=no_pitch, detections=det)
    assert r.decision.verdict is Verdict.UNDECIDABLE
    assert r.pitch_xy is None
    assert r.calibration.status is CalibStatus.FAILED
