"""Tests for HomographySmoother: EMA temporal smoothing of homographies."""

import numpy as np
import pytest

from pipeline.calibrate import SMOOTH_ALPHA, HomographySmoother, _SMOOTH_GRID_M
from pipeline.pitch import PITCH_LENGTH_M, PITCH_WIDTH_M
from pipeline.project import pitch_to_image

# Two synthetic pitch->image homographies (H[2,2] == 1): H_B is H_A with the
# translation changed to (160, 740).
H_A = np.array(
    [
        [8.0, 1.5, 100.0],
        [0.3, -6.0, 700.0],
        [0.0005, 0.002, 1.0],
    ],
    dtype=np.float64,
)
H_B = H_A.copy()
H_B[0, 2] = 160.0
H_B[1, 2] = 740.0

GRID = _SMOOTH_GRID_M
PROJ_A = pitch_to_image(H_A, GRID)
PROJ_B = pitch_to_image(H_B, GRID)


def _grid_dist(H: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-grid-point pixel distance between H's grid projection and ref."""
    return np.linalg.norm(pitch_to_image(H, GRID) - ref, axis=1)


def test_grid_shape_and_extent():
    assert GRID.shape == (15, 2)
    assert GRID.dtype == np.float64
    assert GRID[:, 0].min() == pytest.approx(0.0)
    assert GRID[:, 0].max() == pytest.approx(PITCH_LENGTH_M)
    assert GRID[:, 1].min() == pytest.approx(0.0)
    assert GRID[:, 1].max() == pytest.approx(PITCH_WIDTH_M)


def test_first_update_returns_input():
    s = HomographySmoother()
    H = s.update(H_A)
    assert np.max(_grid_dist(H, PROJ_A)) < 1e-3


def test_constant_input_unchanged():
    s = HomographySmoother()
    for _ in range(10):
        H = s.update(H_A)
        assert np.max(_grid_dist(H, PROJ_A)) < 1e-3


def test_step_converges_monotonically():
    s = HomographySmoother()
    s.update(H_A)  # seed the history
    prev = np.inf
    for i in range(20):
        H = s.update(H_B)
        d = np.max(_grid_dist(H, PROJ_B))
        assert d <= prev + 1e-4  # monotonically decreasing (float32 refit noise)
        prev = d
        if i == 0:
            # first update after the step is NOT already equal to H_B
            # (alpha < 1: the output is still 40% of the way on H_A)
            assert d > 1e-3
    assert prev < 0.01


def test_first_post_step_output_is_ema_mixture():
    s = HomographySmoother()
    s.update(H_A)
    H = s.update(H_B)
    expected = SMOOTH_ALPHA * PROJ_B + (1.0 - SMOOTH_ALPHA) * PROJ_A
    assert np.max(_grid_dist(H, expected)) < 1e-3


def test_reset_drops_history():
    s = HomographySmoother()
    assert not s.has_history
    s.update(H_A)
    assert s.has_history
    s.reset()
    assert not s.has_history
    H = s.update(H_B)
    assert s.has_history
    assert np.max(_grid_dist(H, PROJ_B)) < 1e-3


def test_alpha_one_returns_input_unchanged():
    s = HomographySmoother(alpha=1.0)
    for H_in in (H_A, H_B, H_A):
        H = s.update(H_in)
        assert np.max(_grid_dist(H, pitch_to_image(H_in, GRID))) < 1e-3


def test_output_normalised_float64():
    s = HomographySmoother()
    H = s.update(H_A)
    assert H.shape == (3, 3)
    assert H.dtype == np.float64
    assert H[2, 2] == 1.0
    s.update(H_B)  # exercise the with-history branch too
    H = s.update(H_B)
    assert H.dtype == np.float64
    assert H[2, 2] == 1.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
