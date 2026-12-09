"""Pure offside law logic.

Implements the semi-automated offside decision exactly per the rules in the
architecture notes. All functions are pure: no I/O, no prints, no global state.

Pitch coordinates are in metres: ``x`` runs along the length ``[0, pitch_length]``
and ``y`` across the width. Only ``x`` matters for the offside law.
"""

import numpy as np

from pipeline.types import OffsideDecision, Verdict

__all__ = ["decide_offside"]

# Restarts at which offside does not apply (rule 2).
_RESTARTS_NOT_APPLICABLE = {"goal_kick", "throw_in", "corner_kick"}


def _depth(x, attack_dir: int, pitch_length: float):
    """Depth along the direction of attack.

    ``depth(x) = x`` for ``attack_dir == +1`` else ``pitch_length - x``.
    Larger depth = nearer the opponents' goal line. Works on a scalar or an
    array of ``x`` values.
    """
    return x if attack_dir == 1 else pitch_length - x


def decide_offside(
    attacker_xy: np.ndarray,
    ball_xy: np.ndarray | None,
    defenders_xy: np.ndarray,
    attack_dir: int,
    pitch_length: float,
    restart: str = "open_play",
    tolerance_m: float = 0.0,
) -> OffsideDecision:
    """Decide offside/onside for a single attacker.

    Args:
        attacker_xy: (2,) attacker position in pitch metres.
        ball_xy: (2,) ball position, or ``None`` if not detected.
        defenders_xy: (M,2) opponent positions in pitch metres (M may be 0).
        attack_dir: +1 or -1, the direction of attack along ``x``.
        pitch_length: pitch length in metres.
        restart: "open_play" or a restart type; see rule 2.
        tolerance_m: if > 0, margins within this band are "too close to call".

    Returns:
        An :class:`OffsideDecision`. For NOT_APPLICABLE / UNDECIDABLE all
        numeric fields are ``None``.
    """
    if attack_dir not in (1, -1):
        raise ValueError(f"attack_dir must be +1 or -1, got {attack_dir!r}")

    attacker_xy = np.asarray(attacker_xy, dtype=np.float64).reshape(2)
    defenders_xy = np.asarray(defenders_xy, dtype=np.float64).reshape(-1, 2)
    m = defenders_xy.shape[0]

    # Rule 2: restarts where offside does not apply (before the M<2 check).
    if restart in _RESTARTS_NOT_APPLICABLE:
        return OffsideDecision(
            verdict=Verdict.NOT_APPLICABLE,
            offside_line_x_m=None,
            defender_line_x_m=None,
            ball_line_x_m=None,
            second_last_defender_idx=None,
            margin_m=None,
            reasons=(f"restart: {restart}",),
        )

    # Rule 3: need at least two opponents to define the second-last line.
    if m < 2:
        return OffsideDecision(
            verdict=Verdict.UNDECIDABLE,
            offside_line_x_m=None,
            defender_line_x_m=None,
            ball_line_x_m=None,
            second_last_defender_idx=None,
            margin_m=None,
            reasons=("second-last opponent not visible",),
        )

    attacker_x = float(attacker_xy[0])
    attacker_depth = float(_depth(attacker_x, attack_dir, pitch_length))

    # Rule 5: second-last opponent = 2nd-largest depth among ALL defenders
    # (goalkeeper included; do not assume the keeper is deepest). Stable sort
    # so ties resolve to the earlier index.
    defender_depths = _depth(defenders_xy[:, 0], attack_dir, pitch_length)
    order = np.argsort(-defender_depths, kind="stable")
    second_last_idx = int(order[1])
    second_last_depth = float(defender_depths[second_last_idx])

    # Rule 6: ball line = ball depth; missing ball falls back to defender line.
    ball_missing = ball_xy is None
    if ball_missing:
        ball_depth = None
    else:
        ball_x = float(np.asarray(ball_xy, dtype=np.float64).reshape(2)[0])
        ball_depth = float(_depth(ball_x, attack_dir, pitch_length))

    # Rule 7: governing depth = max(defender depth, ball depth); margin is the
    # attacker depth minus the governing depth (>0 means beyond the line).
    governing_depth = second_last_depth if ball_depth is None else max(second_last_depth, ball_depth)
    margin = attacker_depth - governing_depth

    defender_line_x = float(_depth(second_last_depth, attack_dir, pitch_length))
    ball_line_x = None if ball_depth is None else float(_depth(ball_depth, attack_dir, pitch_length))
    offside_line_x = float(_depth(governing_depth, attack_dir, pitch_length))

    reasons: list[str] = []
    own_half = attacker_depth <= pitch_length / 2.0
    if own_half:
        reasons.append("not in opponents' half")
    if ball_missing:
        reasons.append("ball_not_detected")

    # Rule 4: own half (level with halfway counts as own half) -> onside.
    if own_half:
        verdict = Verdict.ONSIDE
    else:
        # Rule 8: tolerance band, then offside/onside (level = onside).
        if tolerance_m > 0 and abs(margin) <= tolerance_m:
            verdict = Verdict.TOO_CLOSE
        elif margin > 0:
            verdict = Verdict.OFFSIDE
        else:
            verdict = Verdict.ONSIDE

    return OffsideDecision(
        verdict=verdict,
        offside_line_x_m=offside_line_x,
        defender_line_x_m=defender_line_x,
        ball_line_x_m=ball_line_x,
        second_last_defender_idx=second_last_idx,
        margin_m=float(margin),
        reasons=tuple(reasons),
    )
