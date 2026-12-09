"""Goalkeeper team assignment and attack-direction inference.

Pure numpy helpers. Coordinates are in pitch metres: x along the length
[0, pitch_length] (goal lines at x=0 and x=pitch_length), y across. Team ids
are ints 0 or 1.
"""

import numpy as np

__all__ = [
    "assign_goalkeepers",
    "infer_attack_direction",
]


def assign_goalkeepers(
    gk_xy: np.ndarray, outfield_xy: np.ndarray, outfield_team: np.ndarray
) -> np.ndarray:
    """Assign each goalkeeper to the nearest team's outfield centroid.

    Args:
        gk_xy: (G,2) goalkeeper positions in metres.
        outfield_xy: (N,2) outfield player positions in metres.
        outfield_team: (N,) team id (0 or 1) for each outfield player.

    Returns:
        (G,) int array of team ids. Each keeper gets the team whose outfield
        centroid (mean xy of that team's players) is nearest (Euclidean).

    Raises:
        ValueError: if both teams have no outfield players and G > 0.
    """
    gk_xy = np.asarray(gk_xy, dtype=np.float64).reshape(-1, 2)
    outfield_xy = np.asarray(outfield_xy, dtype=np.float64).reshape(-1, 2)
    outfield_team = np.asarray(outfield_team, dtype=np.int64).reshape(-1)

    g = gk_xy.shape[0]
    if g == 0:
        return np.empty((0,), dtype=np.int64)

    centroids: dict[int, np.ndarray] = {}
    for team in (0, 1):
        mask = outfield_team == team
        if mask.any():
            centroids[team] = outfield_xy[mask].mean(axis=0)

    if not centroids:
        raise ValueError("both teams have no outfield players")

    # Only one team has outfield players: every keeper belongs to it.
    if len(centroids) == 1:
        team = next(iter(centroids))
        return np.full(g, team, dtype=np.int64)

    c0 = centroids[0]
    c1 = centroids[1]
    d0 = np.linalg.norm(gk_xy - c0, axis=1)
    d1 = np.linalg.norm(gk_xy - c1, axis=1)
    return np.where(d0 <= d1, 0, 1).astype(np.int64)


def infer_attack_direction(
    def_outfield_xy: np.ndarray,
    def_gk_xy: np.ndarray | None,
    pitch_length: float,
) -> tuple[int, str]:
    """Infer which goal line the attacking team is attacking.

    The defending team guards the goal nearest to it, so the attackers attack
    towards that goal. Returns ``(dir, basis)`` where ``dir`` is +1 if the
    attack is towards x=pitch_length, -1 if towards x=0.

    Args:
        def_outfield_xy: (N,2) defending team's outfield positions.
        def_gk_xy: (2,) or (1,2) defending goalkeeper position, or None.
        pitch_length: pitch length in metres.

    Returns:
        ``(dir, basis)``. If a goalkeeper is present, its side decides
        (basis "defending_goalkeeper"); otherwise the defending team's mean x
        decides (basis "defending_team_mean_x"). Exactly at the halfway line
        falls to -1 (strict >).

    Raises:
        ValueError: if no goalkeeper and no defending outfield players.
    """
    half = float(pitch_length) / 2.0

    if def_gk_xy is not None:
        gk = np.asarray(def_gk_xy, dtype=np.float64).reshape(-1, 2)
        d = 1 if gk[0, 0] > half else -1
        return (d, "defending_goalkeeper")

    outfield = np.asarray(def_outfield_xy, dtype=np.float64).reshape(-1, 2)
    if outfield.shape[0] == 0:
        raise ValueError("no goalkeeper and no defending outfield players")

    mean_x = outfield[:, 0].mean()
    d = 1 if mean_x > half else -1
    return (d, "defending_team_mean_x")
