import numpy as np
import pytest

from pipeline import project


def _two_boxes() -> np.ndarray:
    return np.array(
        [
            [10.0, 20.0, 30.0, 40.0],
            [100.0, 50.0, 140.0, 90.0],
        ]
    )


H_P2I = np.array(
    [
        [8.0, 1.5, 100.0],
        [0.3, -6.0, 700.0],
        [0.0005, 0.002, 1.0],
    ]
)
H_I2P = np.linalg.inv(H_P2I)


# --- ground points ---------------------------------------------------------


def test_bottom_center_values():
    pts = project.bottom_center(_two_boxes())
    assert pts.shape == (2, 2)
    assert pts.dtype == np.float64
    np.testing.assert_allclose(pts, [[20.0, 40.0], [120.0, 90.0]])


def test_centroid_values():
    pts = project.centroid(_two_boxes())
    assert pts.shape == (2, 2)
    assert pts.dtype == np.float64
    np.testing.assert_allclose(pts, [[20.0, 30.0], [120.0, 70.0]])


def test_ground_points_registry():
    assert set(project.GROUND_POINTS) == {"bottom_center", "centroid"}
    for fn in project.GROUND_POINTS.values():
        pts = fn(_two_boxes())
        assert pts.shape == (2, 2)
        assert pts.dtype == np.float64


# --- projection ------------------------------------------------------------


def test_round_trip_nontrivial_homography():
    pts = np.array([[10.0, 5.0], [55.0, 35.0], [110.0, 68.0]])
    img = project.pitch_to_image(H_P2I, pts)
    assert img.shape == (3, 2)
    back = project.image_to_pitch(H_I2P, img)
    np.testing.assert_allclose(back, pts, atol=1e-6)


def test_identity_homography_returns_input():
    I = np.eye(3)
    pts = np.array([[1.0, 2.0], [3.0, 4.0], [7.5, 8.5]])
    np.testing.assert_allclose(project.pitch_to_image(I, pts), pts)
    np.testing.assert_allclose(project.image_to_pitch(I, pts), pts)


def test_single_point_shape_2_returns_1x2():
    out = project.pitch_to_image(H_P2I, np.array([10.0, 5.0]))
    assert out.shape == (1, 2)
    assert out.dtype == np.float64
    out2 = project.pitch_to_image(H_P2I, np.array([[10.0, 5.0]]))
    np.testing.assert_allclose(out, out2)
    out3 = project.image_to_pitch(H_I2P, out)
    assert out3.shape == (1, 2)
    np.testing.assert_allclose(out3, np.array([[10.0, 5.0]]), atol=1e-6)


def test_empty_input_returns_empty_0x2():
    out = project.image_to_pitch(H_I2P, np.empty((0, 2)))
    assert out.shape == (0, 2)
    assert out.dtype == np.float64
    out = project.pitch_to_image(H_P2I, np.empty((0, 2)))
    assert out.shape == (0, 2)
    assert out.dtype == np.float64


# --- select_player ---------------------------------------------------------


def test_select_player_nested_boxes_picks_smaller():
    boxes = np.array(
        [
            [0.0, 0.0, 200.0, 200.0],  # outer
            [80.0, 80.0, 120.0, 120.0],  # inner
        ]
    )
    assert project.select_player(boxes, np.array([100.0, 100.0])) == 1


def test_select_player_click_outside_within_max_dist():
    boxes = np.array([[100.0, 100.0, 140.0, 140.0]])  # bottom_center (120, 140)
    click = np.array([120.0, 160.0])  # 20 px below bottom_center
    assert project.select_player(boxes, click) == 0


def test_select_player_too_far_returns_none():
    boxes = np.array([[100.0, 100.0, 140.0, 140.0]])  # bottom_center (120, 140)
    click = np.array([120.0, 200.0])  # 60 px > default 50
    assert project.select_player(boxes, click) is None


def test_select_player_custom_max_dist():
    boxes = np.array([[100.0, 100.0, 140.0, 140.0]])  # bottom_center (120, 140)
    click = np.array([120.0, 200.0])  # 60 px away
    assert project.select_player(boxes, click, max_dist_px=60.0) == 0
    assert project.select_player(boxes, click, max_dist_px=59.0) is None


def test_select_player_empty_boxes_returns_none():
    assert project.select_player(np.empty((0, 4)), np.array([0.0, 0.0])) is None


def test_select_player_edge_click_counts_as_inside():
    boxes = np.array([[0.0, 0.0, 100.0, 100.0]])
    for corner in [(0.0, 0.0), (100.0, 0.0), (0.0, 100.0), (100.0, 100.0)]:
        assert project.select_player(boxes, np.array(corner)) == 0


def test_select_player_picks_nearest_bottom_center():
    boxes = np.array(
        [
            [0.0, 0.0, 40.0, 40.0],  # bottom_center (20, 40)
            [100.0, 0.0, 140.0, 40.0],  # bottom_center (120, 40)
        ]
    )
    click = np.array([110.0, 55.0])  # outside both; nearer to box 1
    assert project.select_player(boxes, click) == 1


def test_select_player_inside_beats_closer_outside():
    boxes = np.array(
        [
            [0.0, 0.0, 200.0, 100.0],  # contains click; bottom_center (100, 100)
            [90.0, 80.0, 110.0, 90.0],  # outside; bottom_center (100, 90) is closer
        ]
    )
    click = np.array([100.0, 92.0])  # inside box 0 only
    assert project.select_player(boxes, click) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
