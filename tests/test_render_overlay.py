import cv2
import numpy as np
import pytest

from pipeline import render
from pipeline.pitch import VERTICES_M
from pipeline.project import pitch_to_image
from pipeline.types import CalibStatus, Calibration, Keypoints

# Synthetic homography: pitch (metres) -> 1920x1080 image.
H = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [60, 0], [60, 70], [0, 70]]),
    np.float32([[150, 180], [1750, 180], [2400, 1150], [-500, 1150]]),
).astype(np.float64)

W, H_IMG = 1920, 1080
N = len(VERTICES_M)

MAGENTA = np.array([255, 0, 255], dtype=np.uint8)
GREEN = np.array([0, 255, 0], dtype=np.uint8)
RED = np.array([0, 0, 255], dtype=np.uint8)
BANNER_OK = np.array([0, 160, 0], dtype=np.uint8)
BANNER_REUSED = np.array([0, 165, 255], dtype=np.uint8)
BANNER_FAILED = np.array([0, 0, 200], dtype=np.uint8)


def _make_calib(
    status: CalibStatus,
    H_p2i: np.ndarray | None = H,
    inlier_mask: np.ndarray | None = None,
    conf: np.ndarray | None = None,
    reproj: float = 1.23,
    flags: tuple[str, ...] = ("some_flag",),
) -> Calibration:
    xy = pitch_to_image(H, VERTICES_M)
    if inlier_mask is None:
        inlier_mask = np.ones(N, dtype=bool)
    if conf is None:
        conf = np.full(N, 0.9)
    return Calibration(
        H_p2i=H_p2i,
        H_i2p=None,
        status=status,
        flags=flags,
        keypoints=Keypoints(xy=xy, conf=conf),
        inlier_mask=inlier_mask,
        reproj_error_px=reproj,
    )


def _has_color(img: np.ndarray, color: np.ndarray) -> bool:
    return bool((img == color).all(axis=2).any())


# --- OK --------------------------------------------------------------------


def test_ok_banner_magenta_input_unchanged():
    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    out = render.draw_calibration_overlay(frame, _make_calib(CalibStatus.OK))

    # Banner colour at the top.
    np.testing.assert_array_equal(out[5, 5], BANNER_OK)
    # Some magenta (projected pitch edges) below the banner.
    assert _has_color(out[40:], MAGENTA)
    # Input frame untouched; shape/dtype preserved.
    assert np.all(frame == 0)
    assert out.shape == (H_IMG, W, 3)
    assert out.dtype == np.uint8


def test_fully_visible_edge_midpoint_is_magenta():
    # Edge (10, 11) is the front edge of the left penalty area; verify both
    # projected ends are inside the image before relying on it.
    i, j = 10, 11
    p1 = pitch_to_image(H, VERTICES_M[i - 1])[0]
    p2 = pitch_to_image(H, VERTICES_M[j - 1])[0]
    for p in (p1, p2):
        assert 0 <= p[0] < W and 0 <= p[1] < H_IMG
    mid = (p1 + p2) / 2
    assert mid[1] >= 40  # below the banner

    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    out = render.draw_calibration_overlay(frame, _make_calib(CalibStatus.OK))
    col, row = int(round(mid[0])), int(round(mid[1]))
    np.testing.assert_array_equal(out[row, col], MAGENTA)


def test_inlier_green_at_centre_noninlier_red_near_location():
    inlier = np.ones(N, dtype=bool)
    inlier[1] = False  # vertex 2 projects to (68, 302), inside the image
    calib = _make_calib(CalibStatus.OK, inlier_mask=inlier)  # conf all 0.9

    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    out = render.draw_calibration_overlay(frame, calib)

    xy = pitch_to_image(H, VERTICES_M)

    # Inlier (vertex 1): filled circle -> green exactly at its centre.
    c1, r1 = int(round(xy[0, 0])), int(round(xy[0, 1]))
    np.testing.assert_array_equal(out[r1, c1], GREEN)

    # Non-inlier with conf >= 0.5 (vertex 2): red ring near its location.
    c2, r2 = int(round(xy[1, 0])), int(round(xy[1, 1]))
    window = out[r2 - 10 : r2 + 11, c2 - 10 : c2 + 11]
    assert _has_color(window, RED)


# --- REUSED / FAILED ---------------------------------------------------------


def test_reused_banner_amber():
    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    out = render.draw_calibration_overlay(frame, _make_calib(CalibStatus.REUSED))
    np.testing.assert_array_equal(out[5, 5], BANNER_REUSED)


def test_failed_no_homography_no_magenta():
    calib = _make_calib(
        CalibStatus.FAILED,
        H_p2i=None,
        inlier_mask=np.zeros(N, dtype=bool),
        conf=np.full(N, 0.3),
        reproj=float("nan"),
        flags=("no_homography",),
    )
    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    out = render.draw_calibration_overlay(frame, calib)

    np.testing.assert_array_equal(out[5, 5], BANNER_FAILED)
    assert not _has_color(out, MAGENTA)


def test_reproj_nan_does_not_raise():
    frame = np.zeros((H_IMG, W, 3), dtype=np.uint8)
    calib = _make_calib(CalibStatus.FAILED, reproj=float("nan"), flags=())
    out = render.draw_calibration_overlay(frame, calib)  # must not raise
    np.testing.assert_array_equal(out[5, 5], BANNER_FAILED)
    assert out.shape == (H_IMG, W, 3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
