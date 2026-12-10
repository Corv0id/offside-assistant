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
    rgb, bgr = app.on_slider(path, 2)
    assert rgb.shape == bgr.shape == (48, 64, 3)
