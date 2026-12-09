import numpy as np
import pytest

from pipeline.calibrate import fit_homography
from pipeline.pitch import VERTICES_M
from pipeline.project import pitch_to_image

N = 32

# Synthetic ground-truth pitch->image homography (H[2,2] == 1).
H_TRUE = np.array(
    [
        [8.0, 1.5, 100.0],
        [0.3, -6.0, 700.0],
        [0.0005, 0.002, 1.0],
    ],
    dtype=np.float64,
)


def _img_pts() -> np.ndarray:
    """Image points obtained by projecting the 32 pitch vertices with H_TRUE."""
    return pitch_to_image(H_TRUE, VERTICES_M)


# --- clean data, all 32 points ---------------------------------------------


def test_clean_data_recovers_homography():
    img_pts = _img_pts()
    H_p2i, H_i2p, inlier_mask, reproj_px = fit_homography(img_pts, VERTICES_M)

    assert H_p2i is not None
    assert H_i2p is not None
    # all 32 points are inliers
    assert inlier_mask.shape == (N,)
    assert inlier_mask.dtype == bool
    assert inlier_mask.all()
    # reprojection error is near zero on clean data
    assert reproj_px < 1e-3
    # normalisation
    assert H_p2i[2, 2] == pytest.approx(1.0)
    assert H_i2p[2, 2] == pytest.approx(1.0)
    # recovered H matches ground truth
    np.testing.assert_allclose(H_p2i, H_TRUE, rtol=1e-4, atol=1e-6)
    # H_i2p is (a scalar multiple of) the inverse of H_p2i
    prod = H_i2p @ H_p2i
    prod = prod / prod[2, 2]  # normalise the scalar multiple
    np.testing.assert_allclose(prod, np.eye(3), rtol=1e-6, atol=1e-8)
    # projected points agree with the synthetic image points
    np.testing.assert_allclose(pitch_to_image(H_p2i, VERTICES_M), img_pts, atol=1e-3)


# --- injected outliers ------------------------------------------------------


def test_injected_outliers_rejected():
    img_pts = _img_pts()
    # shift 4 image points by +200 px -> clear outliers
    outlier_idx = [0, 5, 10, 15]
    img_pts[outlier_idx, 0] += 200.0
    img_pts[outlier_idx, 1] += 200.0

    H_p2i, H_i2p, inlier_mask, reproj_px = fit_homography(img_pts, VERTICES_M)

    assert H_p2i is not None
    assert H_i2p is not None
    # the 4 shifted points are the outliers, the rest are inliers
    for i in outlier_idx:
        assert inlier_mask[i] is np.False_
    for i in range(N):
        if i not in outlier_idx:
            assert inlier_mask[i] is np.True_
    # inlier reprojection is still tiny and H is still recovered
    assert reproj_px < 1e-2
    np.testing.assert_allclose(H_p2i, H_TRUE, rtol=1e-3, atol=1e-3)


# --- small gaussian noise ---------------------------------------------------


def test_gaussian_noise_reproj_bounded():
    rng = np.random.default_rng(0)
    img_pts = _img_pts()
    img_pts = img_pts + rng.normal(0.0, 1.0, size=img_pts.shape)

    H_p2i, H_i2p, inlier_mask, reproj_px = fit_homography(img_pts, VERTICES_M)

    assert H_p2i is not None
    assert H_i2p is not None
    # 1 px noise is well under the 5 px RANSAC threshold -> all inliers
    assert inlier_mask.all()
    assert 0.0 <= reproj_px < 3.0


# --- fewer than MIN_POINTS --------------------------------------------------


def test_too_few_points_returns_none():
    img_pts = _img_pts()[:3]
    pitch_pts = VERTICES_M[:3]
    H_p2i, H_i2p, inlier_mask, reproj_px = fit_homography(img_pts, pitch_pts)

    assert H_p2i is None
    assert H_i2p is None
    assert inlier_mask.shape == (3,)
    assert inlier_mask.dtype == bool
    assert not inlier_mask.any()
    assert np.isnan(reproj_px)


# --- degenerate input (all identical) ---------------------------------------


def test_degenerate_identical_points_returns_none_no_raise():
    K = 6
    pitch_pts = np.zeros((K, 2), dtype=np.float64)  # all identical
    img_pts = np.zeros((K, 2), dtype=np.float64)
    H_p2i, H_i2p, inlier_mask, reproj_px = fit_homography(img_pts, pitch_pts)

    assert H_p2i is None
    assert H_i2p is None
    assert inlier_mask.shape == (K,)
    assert not inlier_mask.any()
    assert np.isnan(reproj_px)


# --- dtypes / return types --------------------------------------------------


def test_returns_float64_arrays_and_python_float():
    img_pts = _img_pts()
    H_p2i, H_i2p, inlier_mask, reproj_px = fit_homography(img_pts, VERTICES_M)

    assert H_p2i is not None
    assert H_i2p is not None
    assert H_p2i.dtype == np.float64
    assert H_i2p.dtype == np.float64
    assert H_p2i.shape == (3, 3)
    assert H_i2p.shape == (3, 3)
    assert inlier_mask.dtype == bool
    assert isinstance(reproj_px, float)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
