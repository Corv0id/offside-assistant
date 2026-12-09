"""Exhaustive synthetic tests for the pure offside law logic.

All scenarios use ``pitch_length = 120.0``. Pitch coordinates are in metres
with ``x`` along the length and ``y`` across; only ``x`` matters for the law.
"""

import numpy as np
import pytest

from pipeline import offside  # noqa: F401  (importable module)
from pipeline.offside import decide_offside
from pipeline.types import Verdict

PITCH_LENGTH = 120.0


def _xy(x: float, y: float = 0.0) -> np.ndarray:
    return np.array([x, y], dtype=np.float64)


def _def(*xs: float, y: float = 0.0) -> np.ndarray:
    """Build an (N,2) defenders array from x values (all at the same y)."""
    if not xs:
        return np.empty((0, 2), dtype=np.float64)
    return np.array([[x, y] for x in xs], dtype=np.float64)


# --- both attack directions (mirror symmetry) -------------------------------


def test_mirror_same_verdict_and_margin():
    # dir +1: attacker 80, ball 72, defenders 70 & 75.
    d1 = decide_offside(_xy(80), _xy(72), _def(70, 75), +1, PITCH_LENGTH)
    # mirrored: every x -> 120-x, dir -> -1.
    d2 = decide_offside(_xy(120 - 80), _xy(120 - 72), _def(120 - 70, 120 - 75), -1, PITCH_LENGTH)

    assert d1.verdict == d2.verdict == Verdict.OFFSIDE
    np.testing.assert_allclose(d1.margin_m, d2.margin_m)
    assert d1.second_last_defender_idx == d2.second_last_defender_idx
    # line x values are mirrored about the halfway line.
    np.testing.assert_allclose(d1.offside_line_x_m, PITCH_LENGTH - d2.offside_line_x_m)
    np.testing.assert_allclose(d1.defender_line_x_m, PITCH_LENGTH - d2.defender_line_x_m)
    np.testing.assert_allclose(d1.ball_line_x_m, PITCH_LENGTH - d2.ball_line_x_m)


def test_mirror_onside_scenario():
    # attacker in opponents' half but behind the line -> onside; mirror it.
    d1 = decide_offside(_xy(65), _xy(70), _def(70, 75), +1, PITCH_LENGTH)
    d2 = decide_offside(_xy(120 - 65), _xy(120 - 70), _def(120 - 70, 120 - 75), -1, PITCH_LENGTH)
    assert d1.verdict == d2.verdict == Verdict.ONSIDE
    np.testing.assert_allclose(d1.margin_m, d2.margin_m)
    np.testing.assert_allclose(d1.offside_line_x_m, PITCH_LENGTH - d2.offside_line_x_m)


# --- keeper NOT the deepest defender ----------------------------------------


def test_keeper_not_deepest_second_last_is_keeper():
    # GK (idx 0) at 75, an outfield defender (idx 1) at 80 is deeper.
    # 2nd-largest depth is the keeper (75), not the deepest outfield player.
    d = decide_offside(_xy(82), _xy(76), _def(75, 80), +1, PITCH_LENGTH)
    assert d.second_last_defender_idx == 0
    np.testing.assert_allclose(d.defender_line_x_m, 75)
    # ball (76) still governs over the keeper line (75).
    np.testing.assert_allclose(d.offside_line_x_m, 76)
    assert d.verdict == Verdict.OFFSIDE
    np.testing.assert_allclose(d.margin_m, 82 - 76)


def test_keeper_not_deepest_with_three_defenders():
    # depths: GK 70, A 78 (deepest), B 72 -> 2nd-largest is B (idx 2).
    d = decide_offside(_xy(80), _xy(71), _def(70, 78, 72), +1, PITCH_LENGTH)
    assert d.second_last_defender_idx == 2
    np.testing.assert_allclose(d.defender_line_x_m, 72)


# --- ball line stricter than defender line ----------------------------------


def test_ball_line_stricter_than_defender_line():
    # 2nd-largest defender depth = 70 (idx 0); ball at 78 is deeper -> governs.
    d = decide_offside(_xy(80), _xy(78), _def(70, 75), +1, PITCH_LENGTH)
    np.testing.assert_allclose(d.defender_line_x_m, 70)
    np.testing.assert_allclose(d.ball_line_x_m, 78)
    np.testing.assert_allclose(d.offside_line_x_m, 78)  # ball line governs
    assert d.verdict == Verdict.OFFSIDE
    np.testing.assert_allclose(d.margin_m, 80 - 78)


def test_defender_line_stricter_than_ball_line():
    # ball shallower than the second-last defender -> defender line governs.
    d = decide_offside(_xy(80), _xy(65), _def(70, 75), +1, PITCH_LENGTH)
    np.testing.assert_allclose(d.defender_line_x_m, 70)
    np.testing.assert_allclose(d.ball_line_x_m, 65)
    np.testing.assert_allclose(d.offside_line_x_m, 70)  # defender line governs
    assert d.verdict == Verdict.OFFSIDE
    np.testing.assert_allclose(d.margin_m, 80 - 70)


# --- level with the governing line -> onside (margin 0) ---------------------


def test_attacker_level_with_line_onside():
    # governing depth = max(70, 72) = 72; attacker at 72 -> margin 0 -> onside.
    d = decide_offside(_xy(72), _xy(72), _def(70, 75), +1, PITCH_LENGTH)
    np.testing.assert_allclose(d.margin_m, 0.0)
    assert d.verdict == Verdict.ONSIDE


# --- own half ---------------------------------------------------------------


def test_attacker_in_own_half_onside():
    d = decide_offside(_xy(40), _xy(72), _def(70, 75), +1, PITCH_LENGTH)
    assert d.verdict == Verdict.ONSIDE
    assert "not in opponents' half" in d.reasons
    # lines, margin and index are still filled (M >= 2).
    np.testing.assert_allclose(d.offside_line_x_m, 72)
    np.testing.assert_allclose(d.defender_line_x_m, 70)
    np.testing.assert_allclose(d.ball_line_x_m, 72)
    assert d.second_last_defender_idx == 0
    np.testing.assert_allclose(d.margin_m, 40 - 72)


def test_attacker_exactly_on_halfway_onside():
    # level with the halfway line counts as own half.
    d = decide_offside(_xy(60), _xy(72), _def(70, 75), +1, PITCH_LENGTH)
    assert d.verdict == Verdict.ONSIDE
    assert "not in opponents' half" in d.reasons


def test_own_half_missing_ball_reasons():
    d = decide_offside(_xy(40), None, _def(70, 75), +1, PITCH_LENGTH)
    assert d.verdict == Verdict.ONSIDE
    assert "not in opponents' half" in d.reasons
    assert "ball_not_detected" in d.reasons
    assert d.ball_line_x_m is None


# --- restarts -> not applicable ---------------------------------------------


@pytest.mark.parametrize("restart", ["goal_kick", "throw_in", "corner_kick"])
def test_restarts_not_applicable(restart):
    d = decide_offside(_xy(80), _xy(72), _def(70, 75), +1, PITCH_LENGTH, restart=restart)
    assert d.verdict == Verdict.NOT_APPLICABLE
    assert d.offside_line_x_m is None
    assert d.defender_line_x_m is None
    assert d.ball_line_x_m is None
    assert d.second_last_defender_idx is None
    assert d.margin_m is None
    assert d.reasons == (f"restart: {restart}",)


def test_open_play_is_not_not_applicable():
    d = decide_offside(_xy(80), _xy(72), _def(70, 75), +1, PITCH_LENGTH, restart="open_play")
    assert d.verdict != Verdict.NOT_APPLICABLE


# --- M < 2 -> undecidable ----------------------------------------------------


@pytest.mark.parametrize("n", [0, 1])
def test_m_less_than_two_undecidable(n):
    defenders = _def(*[70 + i for i in range(n)])
    d = decide_offside(_xy(80), _xy(72), defenders, +1, PITCH_LENGTH)
    assert d.verdict == Verdict.UNDECIDABLE
    assert d.offside_line_x_m is None
    assert d.defender_line_x_m is None
    assert d.ball_line_x_m is None
    assert d.second_last_defender_idx is None
    assert d.margin_m is None
    assert d.reasons == ("second-last opponent not visible",)


def test_restart_precedes_m_less_than_two():
    # A restart with M < 2 is NOT_APPLICABLE (restart check comes first).
    d = decide_offside(_xy(80), _xy(72), _def(70), +1, PITCH_LENGTH, restart="throw_in")
    assert d.verdict == Verdict.NOT_APPLICABLE
    assert d.reasons == ("restart: throw_in",)


# --- missing ball ------------------------------------------------------------


def test_missing_ball_reason_and_none_line():
    d = decide_offside(_xy(80), None, _def(70, 75), +1, PITCH_LENGTH)
    assert d.ball_line_x_m is None
    assert "ball_not_detected" in d.reasons
    # with no ball the defender line governs.
    np.testing.assert_allclose(d.offside_line_x_m, 70)
    np.testing.assert_allclose(d.defender_line_x_m, 70)
    assert d.verdict == Verdict.OFFSIDE
    np.testing.assert_allclose(d.margin_m, 80 - 70)


def test_ball_present_no_ball_not_detected_reason():
    d = decide_offside(_xy(80), _xy(72), _def(70, 75), +1, PITCH_LENGTH)
    assert "ball_not_detected" not in d.reasons
    assert d.ball_line_x_m is not None


# --- tolerance band ----------------------------------------------------------


def test_tolerance_too_close_small_margins():
    # defender line governs (ball at 65 is shallower); margin = attacker_x - 70.
    d_pos = decide_offside(_xy(70.1), _xy(65), _def(70, 75), +1, PITCH_LENGTH, tolerance_m=0.5)
    assert d_pos.verdict == Verdict.TOO_CLOSE
    np.testing.assert_allclose(d_pos.margin_m, 0.1)

    d_neg = decide_offside(_xy(69.9), _xy(65), _def(70, 75), +1, PITCH_LENGTH, tolerance_m=0.5)
    assert d_neg.verdict == Verdict.TOO_CLOSE
    np.testing.assert_allclose(d_neg.margin_m, -0.1)


def test_tolerance_zero_margin_is_too_close():
    # |margin| == 0 <= tol -> too close (not onside) when a band is set.
    d = decide_offside(_xy(70.0), _xy(65), _def(70, 75), +1, PITCH_LENGTH, tolerance_m=0.5)
    assert d.verdict == Verdict.TOO_CLOSE
    np.testing.assert_allclose(d.margin_m, 0.0)


def test_tolerance_outside_band_offside_and_onside():
    d_pos = decide_offside(_xy(70.6), _xy(65), _def(70, 75), +1, PITCH_LENGTH, tolerance_m=0.5)
    assert d_pos.verdict == Verdict.OFFSIDE
    np.testing.assert_allclose(d_pos.margin_m, 0.6)

    d_neg = decide_offside(_xy(69.4), _xy(65), _def(70, 75), +1, PITCH_LENGTH, tolerance_m=0.5)
    assert d_neg.verdict == Verdict.ONSIDE
    np.testing.assert_allclose(d_neg.margin_m, -0.6)


def test_tolerance_zero_tiny_positive_offside():
    d = decide_offside(_xy(70.001), _xy(65), _def(70, 75), +1, PITCH_LENGTH, tolerance_m=0.0)
    assert d.verdict == Verdict.OFFSIDE
    np.testing.assert_allclose(d.margin_m, 0.001)


def test_tolerance_zero_tiny_negative_onside():
    d = decide_offside(_xy(69.999), _xy(65), _def(70, 75), +1, PITCH_LENGTH, tolerance_m=0.0)
    assert d.verdict == Verdict.ONSIDE
    np.testing.assert_allclose(d.margin_m, -0.001)


# --- input validation --------------------------------------------------------


@pytest.mark.parametrize("bad_dir", [0, 2, -2, 3, 5])
def test_invalid_attack_dir_raises(bad_dir):
    with pytest.raises(ValueError):
        decide_offside(_xy(80), _xy(72), _def(70, 75), bad_dir, PITCH_LENGTH)


# --- return types ------------------------------------------------------------


def test_returned_numbers_are_python_scalars():
    d = decide_offside(_xy(80), _xy(72), _def(70, 75), +1, PITCH_LENGTH)
    assert type(d.offside_line_x_m) is float
    assert type(d.defender_line_x_m) is float
    assert type(d.ball_line_x_m) is float
    assert type(d.margin_m) is float
    assert type(d.second_last_defender_idx) is int
    assert isinstance(d.reasons, tuple)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
