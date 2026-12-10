import cv2
import numpy as np

import app


def test_build_ui():
    assert app.build() is not None


def test_direction_choices_map_to_pipeline_values():
    assert sorted(app.DIRECTIONS.values()) == ["auto", "screen_left", "screen_right"]


def test_video_helpers(tmp_path):
    path = str(tmp_path / "clip.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 40, np.uint8))
    writer.release()
    n, fps = app.video_info(path)
    assert n == 5 and fps == 25
    frame = app.read_frame(path, 3)
    assert frame.shape == (48, 64, 3) and abs(int(frame.mean()) - 120) <= 3
    assert app.read_frame(path, 99) is None


def _keypoints():
    from pipeline.types import Keypoints

    conf = np.zeros(32)
    conf[[0, 1, 2]] = 0.9
    return Keypoints(xy=np.arange(64, dtype=float).reshape(32, 2), conf=conf)


def test_current_keypoints_applies_manual_edits():
    kps = app.current_keypoints(_keypoints(), {"5": [10.0, 20.0]}, [1])
    assert kps.conf[5] == 1.0 and tuple(kps.xy[5]) == (10.0, 20.0)
    assert kps.conf[1] == 0.0 and kps.conf[0] == 0.9


def test_editor_input_freezes_the_handles_as_manual():
    import types

    frame = np.zeros((48, 64, 3), np.uint8)
    evt = types.SimpleNamespace(points={"3": [1.0, 2.0], "7": [5.5, 6.5]})
    value, manual, removed, status = app.on_editor_input(frame, _keypoints(), evt)
    assert sorted(value["points"]) == ["3", "7"] and value["outliers"] == []
    assert manual == {"3": [1.0, 2.0], "7": [5.5, 6.5]}
    assert removed == list(range(32))  # auto points not shown in the editor are not used
    kps = app.current_keypoints(_keypoints(), manual, removed)
    assert np.flatnonzero(kps.conf >= 0.5).tolist() == [3, 7]
    assert status.startswith("⚠️")  # two landmarks cannot calibrate


def test_reset_and_clear():
    frame = np.zeros((48, 64, 3), np.uint8)
    value, manual, removed, _ = app.on_reset(frame, _keypoints())
    assert manual == {} and removed == [] and sorted(value["points"]) == ["0", "1", "2"]
    value, manual, removed, _ = app.on_clear(frame, _keypoints())
    assert manual == {} and removed == list(range(32)) and value["points"] == {}


def test_editor_value():
    import landmark_editor

    frame = np.zeros((48, 64, 3), np.uint8)
    v = landmark_editor.editor_value(frame, _keypoints())
    assert v["w"] == 64 and v["h"] == 48 and v["img"].startswith("data:image/jpeg;base64,")
    assert v["points"]["1"] == [2.0, 3.0]
    assert len(v["verts"]) == 32 and len(v["names"]) == 32
    assert all(0 <= i < 32 and 0 <= j < 32 for i, j in v["edges"])
    assert landmark_editor.editor_value(None, None) == {}


def test_annotation_records_landmarks_used():
    import json

    line = app.annotation("/x/clip 1.mp4", 12, [100, 200], next(iter(app.DIRECTIONS)), "open_play", _keypoints())
    item = json.loads(line.split("`")[1])
    assert item["clip"] == "clip 1.mp4" and item["kick_frame"] == 12 and item["click"] == [100, 200]
    assert sorted(item["landmarks"]) == ["0", "1", "2"]


def test_misplaced_landmark_is_reported_as_outlier():
    import cv2

    from pipeline.pitch import VERTICES_M
    from pipeline.project import pitch_to_image

    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [60, 0], [60, 68], [0, 68]]),
                                    np.float32([[150, 180], [1750, 180], [2400, 1150], [-500, 1150]])).astype(float)
    ids = [0, 1, 6, 7, 8, 9, 10, 12]
    xy = pitch_to_image(H, VERTICES_M[ids])
    xy[3] += (40.0, 0.0)  # landmark 7 dragged 40 px off its intersection
    manual = {str(i): p.tolist() for i, p in zip(ids, xy)}
    frame = np.zeros((1080, 1920, 3), np.uint8)  # no grass: the line check abstains
    kps = app.current_keypoints(None, manual, app.ALL_LANDMARKS)
    assert app.outliers(kps, app.calibrate_single(frame, kps)) == [7]
    status = app.calibration_status(frame, kps)
    assert status.startswith("✅") and "7 of 8 landmarks used" in status and "Landmark 7 does not fit" in status


def test_confirm_freezes_the_shown_landmarks():
    frame = np.zeros((48, 64, 3), np.uint8)
    value, manual, removed, _ = app.on_confirm(frame, _keypoints(), {}, [])
    assert sorted(manual) == ["0", "1", "2"] and removed == list(range(32))
    assert sorted(value["points"]) == ["0", "1", "2"]
    assert app.user_confirmed(manual, removed)


def test_annotation_records_the_defender_click():
    import json

    line = app.annotation("/x/c.mp4", 3, [10, 20], next(iter(app.DIRECTIONS)), "open_play", _keypoints(), [30.4, 40.6])
    item = json.loads(line.split("`")[1])
    assert item["defender_click"] == [30, 40]
    assert "defender_click" not in json.loads(app.annotation("/x/c.mp4", 3, [10, 20], next(iter(app.DIRECTIONS)),
                                                              "open_play", _keypoints()).split("`")[1])
