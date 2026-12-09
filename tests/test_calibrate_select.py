import numpy as np
import pytest

from pipeline.calibrate import (
    KP_CONF_THRESHOLD,
    MIN_POINTS,
    has_min_points,
    select_correspondences,
)
from pipeline.pitch import VERTICES_M
from pipeline.types import Keypoints

N = 32


def _kps(xy=None, conf=None) -> Keypoints:
    if xy is None:
        xy = np.zeros((N, 2))
    if conf is None:
        conf = np.ones(N)
    return Keypoints(
        xy=np.asarray(xy, dtype=np.float64), conf=np.asarray(conf, dtype=np.float64)
    )


# --- all pass --------------------------------------------------------------


def test_all_conf_one_selects_everything():
    xy = np.arange(N * 2, dtype=np.float64).reshape(N, 2)
    kps = _kps(xy=xy, conf=np.ones(N))
    img_pts, pitch_pts, mask = select_correspondences(kps)
    assert mask.shape == (N,)
    assert mask.dtype == bool
    assert mask.all()
    assert img_pts.shape == (N, 2)
    assert pitch_pts.shape == (N, 2)
    np.testing.assert_array_equal(img_pts, xy)
    np.testing.assert_array_equal(pitch_pts, VERTICES_M)


# --- threshold edges -------------------------------------------------------


def test_conf_exactly_threshold_selected_just_below_not():
    conf = np.ones(N)
    conf[0] = KP_CONF_THRESHOLD  # exactly equal -> selected (>=)
    conf[1] = KP_CONF_THRESHOLD - 1e-6  # just below -> excluded
    img_pts, pitch_pts, mask = select_correspondences(_kps(conf=conf))
    assert mask[0] is np.True_
    assert mask[1] is np.False_
    assert mask.sum() == N - 1
    # the kept set excludes only index 1
    assert np.array_equal(np.flatnonzero(mask), np.arange(N)[np.arange(N) != 1])


# --- custom conf_thr -------------------------------------------------------


def test_custom_conf_thr_honoured():
    conf = np.full(N, 0.6)
    # default thr (0.5) -> all pass
    _, _, mask_default = select_correspondences(_kps(conf=conf))
    assert mask_default.all()
    # higher thr (0.7) -> none pass
    _, _, mask_high = select_correspondences(_kps(conf=conf), conf_thr=0.7)
    assert not mask_high.any()
    # exactly-equal thr (0.6) -> all pass
    _, _, mask_eq = select_correspondences(_kps(conf=conf), conf_thr=0.6)
    assert mask_eq.all()


# --- NaN handling ----------------------------------------------------------


def test_nan_xy_excluded_despite_high_conf():
    xy = np.ones((N, 2))
    xy[5, 0] = np.nan  # non-finite x
    xy[7, 1] = np.inf  # non-finite y
    kps = _kps(xy=xy, conf=np.ones(N))
    img_pts, pitch_pts, mask = select_correspondences(kps)
    assert mask[5] is np.False_
    assert mask[7] is np.False_
    assert mask.sum() == N - 2
    # no non-finite values leak into the output
    assert np.all(np.isfinite(img_pts))


# --- correspondence / order ------------------------------------------------


def test_order_preserved_same_index():
    # distinct xy per index so the source index can be recovered
    xy = np.stack([np.arange(N, dtype=np.float64) * 1000.0, np.arange(N) * 500.0 + 1.0], axis=1)
    conf = np.ones(N)
    conf[2] = 0.0  # drop one to exercise a non-contiguous selection
    img_pts, pitch_pts, mask = select_correspondences(_kps(xy=xy, conf=conf))
    assert img_pts.shape == pitch_pts.shape
    for j in range(img_pts.shape[0]):
        i = int(np.flatnonzero(mask)[j])
        np.testing.assert_array_equal(img_pts[j], xy[i])
        np.testing.assert_array_equal(pitch_pts[j], VERTICES_M[i])


# --- dtypes and shapes -----------------------------------------------------


def test_dtypes_float64_and_shapes_including_empty():
    # all pass
    img_pts, pitch_pts, mask = select_correspondences(_kps())
    assert img_pts.dtype == np.float64
    assert pitch_pts.dtype == np.float64
    assert img_pts.shape == (N, 2)
    assert pitch_pts.shape == (N, 2)
    assert mask.dtype == bool
    assert mask.shape == (N,)

    # nothing passes -> empty (0,2) float64
    img_pts, pitch_pts, mask = select_correspondences(_kps(conf=np.zeros(N)))
    assert mask.dtype == bool
    assert mask.shape == (N,)
    assert not mask.any()
    assert img_pts.shape == (0, 2)
    assert pitch_pts.shape == (0, 2)
    assert img_pts.dtype == np.float64
    assert pitch_pts.dtype == np.float64


# --- has_min_points --------------------------------------------------------


def test_has_min_points_threshold():
    assert has_min_points(np.zeros(N, dtype=bool)) is False  # 0 -> False
    m3 = np.zeros(N, dtype=bool)
    m3[:3] = True
    assert has_min_points(m3) is False  # 3 -> False
    m4 = np.zeros(N, dtype=bool)
    m4[:4] = True
    assert has_min_points(m4) is True  # 4 -> True
    assert has_min_points(np.ones(N, dtype=bool)) is True  # 32 -> True


def test_min_points_constant_is_four():
    assert MIN_POINTS == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
