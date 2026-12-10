import numpy as np
import pytest

from pipeline import teams
from pipeline.pitch import PITCH_LENGTH_M


# --- assign_goalkeepers ----------------------------------------------------


def _two_separated_teams() -> tuple[np.ndarray, np.ndarray]:
    """Two well-separated teams: team 0 near x=20, team 1 near x=100."""
    outfield_xy = np.array(
        [
            [20.0, 30.0],
            [22.0, 35.0],
            [100.0, 30.0],
            [102.0, 35.0],
        ]
    )
    outfield_team = np.array([0, 0, 1, 1])
    return outfield_xy, outfield_team


def test_assign_goalkeepers_one_keeper_near_each():
    outfield_xy, outfield_team = _two_separated_teams()
    gk_xy = np.array([[20.0, 30.0], [100.0, 30.0]])
    out = teams.assign_goalkeepers(gk_xy, outfield_xy, outfield_team)
    assert out.shape == (2,)
    assert out.dtype.kind == "i"
    np.testing.assert_array_equal(out, [0, 1])


def test_assign_goalkeepers_order_preserved_swapped():
    outfield_xy, outfield_team = _two_separated_teams()
    # Same two keepers, given in swapped order -> ids swap too.
    gk_xy = np.array([[100.0, 30.0], [20.0, 30.0]])
    out = teams.assign_goalkeepers(gk_xy, outfield_xy, outfield_team)
    np.testing.assert_array_equal(out, [1, 0])


def test_assign_goalkeepers_empty_gk():
    outfield_xy, outfield_team = _two_separated_teams()
    out = teams.assign_goalkeepers(np.empty((0, 2)), outfield_xy, outfield_team)
    assert out.shape == (0,)
    assert out.dtype.kind == "i"


def test_assign_goalkeepers_one_team_empty():
    # Only team 0 has outfield players -> every keeper gets team 0.
    outfield_xy = np.array([[20.0, 30.0], [22.0, 35.0], [21.0, 33.0]])
    outfield_team = np.array([0, 0, 0])
    gk_xy = np.array([[50.0, 10.0], [110.0, 60.0]])
    out = teams.assign_goalkeepers(gk_xy, outfield_xy, outfield_team)
    np.testing.assert_array_equal(out, [0, 0])


def test_assign_goalkeepers_both_empty_raises():
    with pytest.raises(ValueError):
        teams.assign_goalkeepers(
            np.array([[50.0, 10.0]]), np.empty((0, 2)), np.empty((0,), dtype=int)
        )


# --- infer_attack_direction ------------------------------------------------


def test_infer_direction_keeper_right():
    d, basis = teams.infer_attack_direction(
        np.empty((0, 2)), np.array([115.0, 35.0]), PITCH_LENGTH_M
    )
    assert d == 1
    assert basis == "defending_goalkeeper"


def test_infer_direction_keeper_left():
    d, basis = teams.infer_attack_direction(
        np.empty((0, 2)), np.array([4.0, 35.0]), PITCH_LENGTH_M
    )
    assert d == -1
    assert basis == "defending_goalkeeper"


def test_infer_direction_keeper_shape_1x2():
    d, basis = teams.infer_attack_direction(
        np.empty((0, 2)), np.array([[115.0, 35.0]]), PITCH_LENGTH_M
    )
    assert d == 1
    assert basis == "defending_goalkeeper"


def test_infer_direction_keeper_overrides_outfield_mean():
    # Keeper at x=110 (right side) but outfield mean at x=40 (left side).
    outfield = np.array([[30.0, 35.0], [50.0, 35.0]])  # mean x = 40
    d, basis = teams.infer_attack_direction(outfield, np.array([110.0, 35.0]), PITCH_LENGTH_M)
    assert d == 1
    assert basis == "defending_goalkeeper"


def test_infer_direction_outfield_mean_right():
    outfield = np.array([[80.0, 35.0], [80.0, 40.0]])  # mean x = 80
    d, basis = teams.infer_attack_direction(outfield, None, PITCH_LENGTH_M)
    assert d == 1
    assert basis == "defending_team_mean_x"


def test_infer_direction_outfield_mean_left():
    outfield = np.array([[30.0, 35.0], [30.0, 40.0]])  # mean x = 30
    d, basis = teams.infer_attack_direction(outfield, None, PITCH_LENGTH_M)
    assert d == -1
    assert basis == "defending_team_mean_x"


def test_infer_direction_outfield_mean_halfway_falls_to_minus():
    # Mean exactly at the halfway line -> strict > fails -> -1.
    outfield = np.array([[PITCH_LENGTH_M / 2, 35.0], [PITCH_LENGTH_M / 2, 40.0]])
    d, basis = teams.infer_attack_direction(outfield, None, PITCH_LENGTH_M)
    assert d == -1
    assert basis == "defending_team_mean_x"


def test_infer_direction_no_keeper_empty_outfield_raises():
    with pytest.raises(ValueError):
        teams.infer_attack_direction(np.empty((0, 2)), None, PITCH_LENGTH_M)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_two_teams_sets_aside_a_colour_matching_neither_team():
    from pipeline.teams import NO_TEAM, _two_teams

    red, blue = [[150.0, 200.0, 150.0]] * 5, [[60.0, 120.0, 60.0]] * 5
    jitter = np.random.default_rng(0).normal(0, 3, (11, 3))
    keeper = [[105.0, 160.0, 105.0]]  # about equally far from both teams
    ids = _two_teams(np.array(red + blue + keeper) + jitter)
    assert ids[10] == NO_TEAM
    assert len(set(ids[:5])) == 1 and len(set(ids[5:10])) == 1 and ids[0] != ids[5]


def test_two_teams_keeps_a_skewed_crop_in_the_nearer_team():
    from pipeline.teams import _two_teams

    white, dark = [[210.0, 118.0, 140.0]] * 6, [[120.0, 115.0, 148.0]] * 6
    jitter = np.random.default_rng(1).normal(0, 2, (13, 3))
    overlapped = [[235.0, 123.0, 133.0]]  # a white shirt brightened/skewed, far nearer to white than to dark
    ids = _two_teams(np.array(white + dark + overlapped) + jitter)
    assert ids[12] == ids[0]
