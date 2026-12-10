from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.types import CalibStatus, Verdict

SAMPLES = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.jpg"))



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


@pytest.mark.slow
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


@pytest.mark.slow
def test_direction_override_mirrors_depth(detectors, frame):
    from pipeline.analyze import analyze_frame

    det = detectors.players.detect(frame)
    click = centre(det.boxes[players(det)[0]])
    a = analyze_frame(frame, click, direction=+1, detectors=detectors, detections=det, n_samples=10)
    b = analyze_frame(frame, click, direction=-1, detectors=detectors, detections=det, n_samples=10)
    assert a.direction_basis == b.direction_basis == "user"
    assert a.attack_dir == 1 and b.attack_dir == -1
    assert a.decision.margin_m != pytest.approx(b.decision.margin_m)


@pytest.mark.slow
def test_restart_not_applicable(detectors, frame):
    from pipeline.analyze import analyze_frame

    det = detectors.players.detect(frame)
    r = analyze_frame(frame, centre(det.boxes[players(det)[0]]), restart="throw_in", detectors=detectors,
                      detections=det, n_samples=5)
    assert r.decision.verdict is Verdict.NOT_APPLICABLE


@pytest.mark.slow
def test_click_on_nothing_is_undecidable(detectors, frame):
    from pipeline.analyze import analyze_frame

    r = analyze_frame(frame, (5.0, 5.0), detectors=detectors, n_samples=5)
    assert r.decision.verdict is Verdict.UNDECIDABLE
    assert r.receiver_idx is None
    assert "no outfield player" in r.decision.reasons[0]


@pytest.mark.slow
def test_failed_calibration_is_undecidable(detectors, frame):
    from pipeline.analyze import analyze_frame
    from pipeline.types import Keypoints

    det = detectors.players.detect(frame)
    no_pitch = Keypoints(xy=np.zeros((32, 2)), conf=np.zeros(32))
    r = analyze_frame(frame, centre(det.boxes[players(det)[0]]), keypoints=no_pitch, detections=det)
    assert r.decision.verdict is Verdict.UNDECIDABLE
    assert r.pitch_xy is None
    assert r.calibration.status is CalibStatus.FAILED


def test_screen_direction_follows_the_landmark_naming():
    """The same view, labelled with the left or the right goal's landmarks, gives opposite pitch directions."""
    import cv2

    from pipeline.analyze import screen_to_pitch_direction

    # +x runs to the right of the screen
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [60, 0], [60, 68], [0, 68]]),
                                    np.float32([[150, 180], [1750, 180], [2400, 1150], [-500, 1150]])).astype(float)
    shape = (1080, 1920, 3)
    assert screen_to_pitch_direction(H, shape, "screen_right") == 1
    assert screen_to_pitch_direction(H, shape, "screen_left") == -1
    # mirrored labelling: +x runs to the left of the screen
    M = H @ np.array([[-1.0, 0, 105], [0, 1, 0], [0, 0, 1]])
    assert screen_to_pitch_direction(M, shape, "screen_right") == -1
    assert screen_to_pitch_direction(M, shape, "screen_left") == 1


@pytest.mark.slow
def test_user_chosen_second_last_defender_overrides_the_automatic_one(detectors, frame):
    from pipeline.analyze import analyze_frame

    det = detectors.players.detect(frame)
    receiver = players(det)[0]
    auto = analyze_frame(frame, centre(det.boxes[receiver]), direction=-1, detectors=detectors, detections=det,
                         n_samples=10)
    # pick an opponent other than the automatic choice
    other = next(i for i in auto.defender_idx.tolist() if i != auto.decision.second_last_defender_idx)
    r = analyze_frame(frame, centre(det.boxes[receiver]), direction=-1, detectors=detectors, detections=det,
                      n_samples=10, defender_xy=centre(det.boxes[other]))
    assert r.decision.second_last_defender_idx == other
    assert "second-last defender chosen by the user" in r.decision.reasons
    depth = lambda x: 105.0 - x  # attacking towards x = 0
    expected_line = max(depth(r.pitch_xy[other, 0]), depth(r.decision.ball_line_x_m) if r.decision.ball_line_x_m else -1)
    assert r.decision.margin_m == pytest.approx(depth(r.pitch_xy[receiver, 0]) - expected_line, abs=1e-6)
