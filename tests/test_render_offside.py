import cv2
import numpy as np
import pytest
import supervision as sv

from pipeline import render
from pipeline.pitch import CONFIG, PITCH_WIDTH_M
from pipeline.project import pitch_to_image
from sports.annotators.soccer import draw_pitch

# Synthetic homography: pitch (metres) -> 1920x1080 image.
H = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [60, 0], [60, 70], [0, 70]]),
    np.float32([[150, 180], [1750, 180], [2400, 1150], [-500, 1150]]),
).astype(np.float64)

W, H_IMG = 1920, 1080


def _bgr(hex_color: str) -> np.ndarray:
    return np.array(sv.Color.from_hex(hex_color).as_bgr(), dtype=np.uint8)


def _cm_to_px(x_m: float, y_m: float, scale: float = 0.1, padding: int = 50):
    """Where a pitch point lands in the top-down image: (col, row)."""
    col = int(x_m * 100.0 * scale) + padding
    row = int(y_m * 100.0 * scale) + padding
    return col, row


# --- draw_offside_line -----------------------------------------------------


def test_draw_offside_line_paints_projected_point():
    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    out = render.draw_offside_line(frame, H, 30.0)

    # The pixel at the projected (30, 35) point lies on the drawn line.
    px = pitch_to_image(H, np.array([[30.0, 35.0]]))[0]
    col, row = int(round(px[0])), int(round(px[1]))
    np.testing.assert_array_equal(out[row, col], np.array(render.OFFSIDE_LINE_BGR))

    # The input frame is never mutated.
    assert np.all(frame == 0)
    # Output shape/dtype unchanged.
    assert out.shape == (H_IMG, W, 3)
    assert out.dtype == np.uint8


def test_draw_offside_line_fully_outside_returns_copy():
    x = 200.0  # far beyond the 120 m pitch length
    pts = pitch_to_image(H, np.array([[x, 0.0], [x, PITCH_WIDTH_M]]))
    # Confirm both projected endpoints are off-image so the "equal" is meaningful.
    for p in pts:
        assert not (0 <= p[0] < W and 0 <= p[1] < H_IMG)

    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    out = render.draw_offside_line(frame, H, x)
    np.testing.assert_array_equal(out, frame)


def test_draw_offside_line_custom_color_and_thickness():
    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    out = render.draw_offside_line(frame, H, 30.0, color=(255, 0, 0), thickness=1)
    px = pitch_to_image(H, np.array([[30.0, 35.0]]))[0]
    col, row = int(round(px[0])), int(round(px[1]))
    np.testing.assert_array_equal(out[row, col], np.array([255, 0, 0]))


# --- render_topdown --------------------------------------------------------


def test_render_topdown_shape_and_colors():
    xy = np.array([[20.0, 35.0], [80.0, 35.0]])  # team 0, team 1
    team_ids = np.array([0, 1])
    ball = np.array([45.0, 25.0])

    out = render.render_topdown(xy, team_ids, ball, line_x_m=50.0, highlight_idx=None)

    assert out.dtype == np.uint8
    assert out.shape == draw_pitch(CONFIG).shape

    c0, r0 = _cm_to_px(20.0, 35.0)
    np.testing.assert_array_equal(out[r0, c0], _bgr("#00BFFF"))

    c1, r1 = _cm_to_px(80.0, 35.0)
    np.testing.assert_array_equal(out[r1, c1], _bgr("#FF1493"))

    # A point on the offside line (x=50 m) away from any player is yellow.
    lc, lr = _cm_to_px(50.0, 5.0)
    np.testing.assert_array_equal(out[lr, lc], np.array((0, 255, 255)))


def test_render_topdown_empty_inputs():
    out = render.render_topdown(
        np.empty((0, 2)), np.empty((0,)), None, None, None
    )
    assert out.dtype == np.uint8
    assert out.shape == draw_pitch(CONFIG).shape
    np.testing.assert_array_equal(out, draw_pitch(CONFIG))


def test_render_topdown_highlight_changes_image():
    xy = np.array([[20.0, 35.0], [80.0, 35.0]])
    team_ids = np.array([0, 1])
    plain = render.render_topdown(xy, team_ids, None, None, None)
    highlighted = render.render_topdown(xy, team_ids, None, None, 0)
    assert not np.array_equal(plain, highlighted)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
