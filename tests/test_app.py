import cv2
import numpy as np

import app


def test_build_ui():
    assert app.build() is not None


def test_direction_choices_map_to_pipeline_values():
    assert sorted(map(str, app.DIRECTIONS.values())) == ["-1", "1", "auto"]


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


def test_landmark_buttons():
    frame = np.zeros((48, 64, 3), np.uint8)
    label = app.LANDMARK_CHOICES[0]
    _, manual, removed, status = app.on_landmark_edit("ignore_auto", frame, _keypoints(), {"3": [1, 2]}, [], label)
    assert removed == list(range(32)) and manual == {"3": [1, 2]}
    assert status.startswith("⚠️")  # one landmark cannot calibrate
    _, manual, removed, _ = app.on_landmark_edit("remove", frame, _keypoints(), {"0": [1, 2]}, [], label)
    assert manual == {} and removed == [0]
    _, manual, removed, _ = app.on_landmark_edit("reset", frame, _keypoints(), {"0": [1, 2]}, [4], label)
    assert manual == {} and removed == []


def test_annotation_records_landmarks_used():
    import json

    line = app.annotation("/x/clip 1.mp4", 12, [100, 200], next(iter(app.DIRECTIONS)), "open_play", _keypoints())
    item = json.loads(line.split("`")[1])
    assert item["clip"] == "clip 1.mp4" and item["kick_frame"] == 12 and item["click"] == [100, 200]
    assert sorted(item["landmarks"]) == ["0", "1", "2"]
