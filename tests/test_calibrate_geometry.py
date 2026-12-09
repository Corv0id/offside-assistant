import numpy as np
import pytest

from pipeline.calibrate import (
    MAX_NORM_COND,
    _hartley_normalizer,
    check_point_geometry,
    normalized_condition,
)
from pipeline.pitch import VERTICES_M
from pipeline.project import pitch_to_image

IMAGE_SHAPE = (1080, 1920, 3)


# --- well-spread points -----------------------------------------------------


def test_well_spread_no_flags():
    # 6 points spanning ~1600 x 800 px, clearly neither collinear nor clustered.
    pts = np.array(
        [
            [100, 100],
            [1700, 100],
            [100, 900],
            [1700, 900],
            [900, 100],
            [900, 900],
        ],
        dtype=np.float64,
    )
    assert check_point_geometry(pts, IMAGE_SHAPE) == ()


# --- near-collinear ---------------------------------------------------------


def test_exactly_collinear_flagged():
    # 5 points on a horizontal line.
    pts = np.array(
        [
            [100, 500],
            [300, 500],
            [500, 500],
            [700, 500],
            [900, 500],
        ],
        dtype=np.float64,
    )
    flags = check_point_geometry(pts, IMAGE_SHAPE)
    assert "near_collinear" in flags


def test_almost_collinear_flagged():
    # A ~1000 px line with a 1 px perpendicular jitter on one point.
    pts = np.array(
        [
            [0, 500],
            [250, 500],
            [500, 500],
            [750, 500],
            [1000, 500],
        ],
        dtype=np.float64,
    )
    pts[1, 1] += 1.0  # 1 px perpendicular jitter
    flags = check_point_geometry(pts, IMAGE_SHAPE)
    assert "near_collinear" in flags


# --- clustered --------------------------------------------------------------


def test_clustered_flagged_not_collinear():
    # 6 well-shaped (square-ish) points inside a 50 x 50 px square.
    pts = np.array(
        [
            [100, 100],
            [150, 100],
            [100, 150],
            [150, 150],
            [125, 100],
            [125, 150],
        ],
        dtype=np.float64,
    )
    assert check_point_geometry(pts, IMAGE_SHAPE) == ("clustered",)


# --- too few points ---------------------------------------------------------


def test_k_less_than_3_both_flags():
    pts = np.array([[100, 100], [200, 200]], dtype=np.float64)
    assert check_point_geometry(pts, IMAGE_SHAPE) == ("near_collinear", "clustered")


# --- image_shape without channels ------------------------------------------


def test_image_shape_without_channels():
    pts = np.array(
        [
            [100, 100],
            [1700, 100],
            [100, 900],
            [1700, 900],
            [900, 100],
            [900, 900],
        ],
        dtype=np.float64,
    )
    # (h, w) with no channel dimension behaves identically to (h, w, c).
    assert check_point_geometry(pts, (1080, 1920)) == ()


# --- _hartley_normalizer ----------------------------------------------------


def test_hartley_normalizer_centroid_and_scale():
    pts = np.array(
        [
            [100, 200],
            [300, 400],
            [500, 100],
            [120, 80],
            [640, 512],
        ],
        dtype=np.float64,
    )
    T = _hartley_normalizer(pts)
    assert T.shape == (3, 3)
    T = np.asarray(T, dtype=np.float64)

    # Apply the similarity to the points (homogeneous).
    homog = np.hstack([pts, np.ones((pts.shape[0], 1))])
    transformed = (T @ homog.T).T[:, :2]

    # centroid ~ 0
    np.testing.assert_allclose(transformed.mean(axis=0), [0.0, 0.0], atol=1e-9)
    # mean distance from origin ~ sqrt(2)
    mean_dist = float(np.linalg.norm(transformed, axis=1).mean())
    assert mean_dist == pytest.approx(np.sqrt(2.0), rel=1e-9)


def test_hartley_normalizer_degenerate_uses_unit_scale():
    # All points identical -> mean distance 0 -> scale 1 (pure translation).
    pts = np.full((4, 2), [3.0, 4.0], dtype=np.float64)
    T = _hartley_normalizer(pts)
    homog = np.hstack([pts, np.ones((pts.shape[0], 1))])
    transformed = (T @ homog.T).T[:, :2]
    # centroid moved to origin, scale 1 (no rescaling)
    np.testing.assert_allclose(transformed, np.zeros((4, 2)), atol=1e-9)
    # diagonal entries are 1.0 (unit scale)
    np.testing.assert_allclose(np.diag(T)[:2], [1.0, 1.0], atol=1e-12)


# --- normalized_condition ---------------------------------------------------


def test_normalized_condition_well_conditioned():
    H_true = np.array(
        [
            [8.0, 1.5, 100.0],
            [0.3, -6.0, 700.0],
            [0.0005, 0.002, 1.0],
        ],
        dtype=np.float64,
    )
    pitch_pts = VERTICES_M
    img_pts = pitch_to_image(H_true, pitch_pts)

    cond = normalized_condition(H_true, img_pts, pitch_pts)
    assert isinstance(cond, float)
    assert np.isfinite(cond)
    assert cond < MAX_NORM_COND


def test_normalized_condition_near_singular():
    H_ns = np.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, 4.0, 6.000001],
            [0.001, 0.002, 1.0],
        ],
        dtype=np.float64,
    )
    pitch_pts = VERTICES_M
    img_pts = pitch_to_image(H_ns, pitch_pts)

    cond = normalized_condition(H_ns, img_pts, pitch_pts)
    assert isinstance(cond, float)
    assert cond > 1e5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
