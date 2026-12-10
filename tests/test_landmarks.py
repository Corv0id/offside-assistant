import numpy as np
import pytest

from pipeline.landmarks import (
    LANDMARK_NAMES,
    landmark_diagram,
    landmark_label,
    with_manual_points,
)
from pipeline.pitch import CONFIG, PITCH_LENGTH_M, PITCH_WIDTH_M, VERTICES_M
from pipeline.types import Keypoints
from sports.annotators.soccer import draw_pitch

# The top-down diagram places a pitch point (x_m, y_m) at pixel
# (col, row) = (x_m * 100 * 0.1 + 50, y_m * 100 * 0.1 + 50).
_SCALE = 0.1
_PADDING = 50


def _vertex_px(i: int) -> tuple[int, int]:
    x_m, y_m = VERTICES_M[i]
    col = int(round(x_m * 100.0 * _SCALE + _PADDING))
    row = int(round(y_m * 100.0 * _SCALE + _PADDING))
    return col, row


# --- LANDMARK_NAMES --------------------------------------------------------


def test_names_count_and_unique():
    assert len(LANDMARK_NAMES) == 32
    assert len(set(LANDMARK_NAMES)) == 32


def test_name_8_is_left_penalty_spot():
    assert "penalty spot" in LANDMARK_NAMES[8]


def test_left_right_side_matches_x():
    half = PITCH_LENGTH_M / 2
    for i, name in enumerate(LANDMARK_NAMES):
        x = VERTICES_M[i, 0]
        if name.startswith("left"):
            assert x < half, (i, name, x)
        elif name.startswith("right"):
            assert x > half, (i, name, x)


def test_top_bottom_side_matches_y():
    half = PITCH_WIDTH_M / 2
    top = [0, 1, 2, 6, 9, 10, 13, 14, 17, 18, 22, 24]
    bottom = [3, 4, 5, 7, 11, 12, 15, 16, 19, 20, 23, 29]
    for i in top:
        assert VERTICES_M[i, 1] < half, (i, LANDMARK_NAMES[i], VERTICES_M[i, 1])
    for i in bottom:
        assert VERTICES_M[i, 1] > half, (i, LANDMARK_NAMES[i], VERTICES_M[i, 1])


# --- landmark_label --------------------------------------------------------


def test_landmark_label_format():
    assert landmark_label(7) == " 7 · left goal area, front corner bottom"


def test_landmark_label_two_digit():
    assert landmark_label(10) == "10 · left penalty arc x front edge, top"


# --- landmark_diagram ------------------------------------------------------


def test_diagram_shape_matches_draw_pitch():
    img = landmark_diagram()
    assert img.shape == draw_pitch(CONFIG).shape
    assert img.dtype == np.uint8


def test_diagram_vertex_8_is_red():
    img = landmark_diagram()
    col, row = _vertex_px(8)
    np.testing.assert_array_equal(img[row, col], np.array((0, 0, 255)))


def test_diagram_draws_numbers():
    # A vertex with white text drawn near it differs from the bare pitch.
    img = landmark_diagram()
    plain = draw_pitch(CONFIG)
    assert not np.array_equal(img, plain)


# --- with_manual_points ----------------------------------------------------


def _base() -> Keypoints:
    xy = np.zeros((32, 2), dtype=np.float64)
    conf = np.zeros(32, dtype=np.float64)
    return Keypoints(xy=xy, conf=conf)


def test_none_base_only_given_points_conf_one():
    out = with_manual_points(None, {5: (10.0, 20.0)}, removed=frozenset())
    assert out.conf[5] == 1.0
    assert out.conf.sum() == 1.0
    np.testing.assert_array_equal(out.xy[5], [10.0, 20.0])


def test_base_preserved_elsewhere():
    base = _base()
    base.xy[3] = (1.0, 2.0)
    base.conf[3] = 0.7
    out = with_manual_points(base, {5: (10.0, 20.0)})
    np.testing.assert_array_equal(out.xy[3], [1.0, 2.0])
    assert out.conf[3] == 0.7
    # untouched indices stay at base values
    assert out.conf[0] == 0.0
    np.testing.assert_array_equal(out.xy[0], [0.0, 0.0])


def test_removed_sets_conf_zero():
    base = _base()
    base.conf[:] = 0.9
    out = with_manual_points(base, {}, removed={4, 5})
    assert out.conf[4] == 0.0
    assert out.conf[5] == 0.0
    assert out.conf[3] == 0.9


def test_points_override_removed():
    base = _base()
    base.conf[:] = 0.9
    out = with_manual_points(base, {5: (10.0, 20.0)}, removed={5})
    assert out.conf[5] == 1.0
    np.testing.assert_array_equal(out.xy[5], [10.0, 20.0])


def test_base_arrays_unchanged_after_call():
    base = _base()
    base.xy[3] = (1.0, 2.0)
    base.conf[3] = 0.7
    before_xy = base.xy.copy()
    before_conf = base.conf.copy()
    with_manual_points(base, {3: (5.0, 6.0)}, removed={3})
    np.testing.assert_array_equal(base.xy, before_xy)
    np.testing.assert_array_equal(base.conf, before_conf)


def test_returned_arrays_are_float64():
    out = with_manual_points(None, {5: (10.0, 20.0)})
    assert out.xy.dtype == np.float64
    assert out.conf.dtype == np.float64


def test_out_of_range_index_raises():
    with pytest.raises(ValueError):
        with_manual_points(None, {32: (1.0, 2.0)})
    with pytest.raises(ValueError):
        with_manual_points(None, {}, removed={-1})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
