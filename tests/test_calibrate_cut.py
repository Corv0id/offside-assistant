"""Tests for camera-cut detection: hist_correlation and is_cut."""

import numpy as np
import pytest

from pipeline.calibrate import (
    HIST_CORR_CUT,
    REPROJ_SPIKE_FACTOR,
    REPROJ_SPIKE_MIN_PX,
    hist_correlation,
    is_cut,
)
from pipeline.pitch import VERTICES_M
from pipeline.project import pitch_to_image

# Synthetic ground-truth pitch->image homography (H[2,2] == 1).
H = np.array(
    [
        [8.0, 1.5, 100.0],
        [0.3, -6.0, 700.0],
        [0.0005, 0.002, 1.0],
    ],
    dtype=np.float64,
)
PITCH_PTS = VERTICES_M[:10]


def _green_frame(seed: int, noise: float) -> np.ndarray:
    """A 'green pitch' frame: BGR ~ (40, 140, 40) plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    base = np.zeros((480, 640, 3), dtype=np.float64)
    base[..., 0] = 40.0  # B
    base[..., 1] = 140.0  # G
    base[..., 2] = 40.0  # R
    base += rng.normal(0.0, noise, size=base.shape)
    return np.clip(base, 0, 255).astype(np.uint8)


def _crowd_frame(seed: int) -> np.ndarray:
    """A very different 'crowd' frame: random colours, red/blue dominated."""
    rng = np.random.default_rng(seed)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.int16)
    frame[..., 1] = np.minimum(frame[..., 1], 60)  # suppress green channel
    return np.clip(frame, 0, 255).astype(np.uint8)


GREEN = _green_frame(seed=0, noise=3.0)
GREEN_NOISY = _green_frame(seed=1, noise=5.0)
CROWD = _crowd_frame(seed=2)


def _img_pts() -> np.ndarray:
    """Image points obtained by projecting PITCH_PTS with H."""
    return pitch_to_image(H, PITCH_PTS)


# --- hist_correlation -------------------------------------------------------


def test_hist_correlation_identical_frames_is_one():
    assert hist_correlation(GREEN, GREEN) == pytest.approx(1.0)


def test_hist_correlation_same_scene_above_threshold():
    assert hist_correlation(GREEN, GREEN_NOISY) > HIST_CORR_CUT


def test_hist_correlation_different_scene_below_threshold():
    assert hist_correlation(GREEN, CROWD) < HIST_CORR_CUT


# --- is_cut: first frame ----------------------------------------------------


def test_is_cut_first_frame_never_cut():
    # prev_frame None short-circuits before any other check.
    assert is_cut(None, GREEN, H, _img_pts(), PITCH_PTS, 1.0) is False


# --- is_cut: scene change ---------------------------------------------------


def test_is_cut_scene_change_detected():
    # green -> crowd: histogram correlation below HIST_CORR_CUT (prev_H None)
    assert is_cut(GREEN, CROWD, None, _img_pts(), PITCH_PTS, None) is True


# --- is_cut: same scene, reprojection ---------------------------------------


def test_is_cut_same_scene_consistent_homography_not_cut():
    # same scene, img_pts exactly where prev_H projects them -> err == 0
    assert is_cut(GREEN, GREEN_NOISY, H, _img_pts(), PITCH_PTS, 1.0) is False


def test_is_cut_reproj_spike_detected():
    img_pts = _img_pts()
    img_pts[:, 0] += 50.0  # err = 50 > max(3 * 1.0, 10) = 10
    assert is_cut(GREEN, GREEN_NOISY, H, img_pts, PITCH_PTS, 1.0) is True


def test_is_cut_small_shift_below_floor_not_cut():
    img_pts = _img_pts()
    img_pts[:, 0] += 8.0  # err = 8 < REPROJ_SPIKE_MIN_PX = 10
    assert is_cut(GREEN, GREEN_NOISY, H, img_pts, PITCH_PTS, 1.0) is False


def test_is_cut_shift_below_scaled_limit_not_cut():
    img_pts = _img_pts()
    img_pts[:, 0] += 25.0  # err = 25 < max(3 * 10.0, 10) = 30
    assert is_cut(GREEN, GREEN_NOISY, H, img_pts, PITCH_PTS, 10.0) is False


def test_is_cut_shift_above_scaled_limit_cut():
    img_pts = _img_pts()
    img_pts[:, 0] += 35.0  # err = 35 > max(3 * 10.0, 10) = 30
    assert is_cut(GREEN, GREEN_NOISY, H, img_pts, PITCH_PTS, 10.0) is True


def test_is_cut_median_none_uses_min_px_floor():
    img_pts = _img_pts()
    img_pts[:, 0] += 50.0  # err = 50 > REPROJ_SPIKE_MIN_PX = 10
    assert is_cut(GREEN, GREEN_NOISY, H, img_pts, PITCH_PTS, None) is True

    img_pts = _img_pts()
    img_pts[:, 0] += 8.0  # err = 8 < 10 -> below the floor
    assert is_cut(GREEN, GREEN_NOISY, H, img_pts, PITCH_PTS, None) is False


def test_is_cut_median_nan_uses_min_px_floor():
    img_pts = _img_pts()
    img_pts[:, 0] += 50.0  # err = 50 > REPROJ_SPIKE_MIN_PX = 10
    assert is_cut(GREEN, GREEN_NOISY, H, img_pts, PITCH_PTS, float("nan")) is True

    img_pts = _img_pts()
    img_pts[:, 0] += 8.0  # err = 8 < 10 -> below the floor
    assert is_cut(GREEN, GREEN_NOISY, H, img_pts, PITCH_PTS, float("nan")) is False


def test_is_cut_constants_match_spec():
    assert HIST_CORR_CUT == 0.5
    assert REPROJ_SPIKE_FACTOR == 3.0
    assert REPROJ_SPIKE_MIN_PX == 10.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
