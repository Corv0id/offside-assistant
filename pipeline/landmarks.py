"""Landmark names, a numbered top-down diagram, and manual keypoint editing.

This module is the human-facing layer over the 32 pitch vertices:

* :data:`LANDMARK_NAMES` gives each vertex a readable name, in ``VERTICES_M``
  order (index ``i`` <-> ``pitch.VERTICES_M[i]``).
* :func:`landmark_label` formats a ``(index, name)`` pair for use as a
  dropdown choice.
* :func:`landmark_diagram` draws a top-down pitch with every vertex marked by
  a red dot and its index, so a user can see which number is which.
* :func:`with_manual_points` lets a user override individual detected
  keypoints (or remove them) without touching the detected ``Keypoints``.

Nothing in this module prints.
"""

import cv2
import numpy as np

from pipeline.pitch import CONFIG, VERTICES_M
from pipeline.types import Keypoints
from sports.annotators.soccer import draw_pitch

__all__ = [
    "LANDMARK_NAMES",
    "landmark_label",
    "landmark_diagram",
    "with_manual_points",
]

# 32 readable names in VERTICES_M order.
LANDMARK_NAMES: tuple[str, ...] = (
    "left corner, top",  # 0
    "left goal line x penalty area, top",  # 1
    "left goal line x goal area, top",  # 2
    "left goal line x goal area, bottom",  # 3
    "left goal line x penalty area, bottom",  # 4
    "left corner, bottom",  # 5
    "left goal area, front corner top",  # 6
    "left goal area, front corner bottom",  # 7
    "left penalty spot",  # 8
    "left penalty area, front corner top",  # 9
    "left penalty arc x front edge, top",  # 10
    "left penalty arc x front edge, bottom",  # 11
    "left penalty area, front corner bottom",  # 12
    "halfway line x touchline, top",  # 13
    "halfway line x centre circle, top",  # 14
    "halfway line x centre circle, bottom",  # 15
    "halfway line x touchline, bottom",  # 16
    "right penalty area, front corner top",  # 17
    "right penalty arc x front edge, top",  # 18
    "right penalty arc x front edge, bottom",  # 19
    "right penalty area, front corner bottom",  # 20
    "right penalty spot",  # 21
    "right goal area, front corner top",  # 22
    "right goal area, front corner bottom",  # 23
    "right corner, top",  # 24
    "right goal line x penalty area, top",  # 25
    "right goal line x goal area, top",  # 26
    "right goal line x goal area, bottom",  # 27
    "right goal line x penalty area, bottom",  # 28
    "right corner, bottom",  # 29
    "centre circle, left point",  # 30
    "centre circle, right point",  # 31
)

# The top-down pitch image produced by ``draw_pitch(CONFIG)`` places a pitch
# point (x_m, y_m) at pixel column ``x_m * 100 * _SCALE + _PADDING`` and row
# ``y_m * 100 * _SCALE + _PADDING`` (scale 0.1, padding 50). Metres->cm only
# happens in render-like code.
_SCALE = 0.1
_PADDING = 50

# BGR colour of the landmark dots.
_RED_BGR = (0, 0, 255)


def landmark_label(i: int) -> str:
    """Return a ``"  <i> · <name>"`` label for vertex ``i`` (dropdown choice)."""
    return f"{i:>2} · {LANDMARK_NAMES[i]}"


def _vertex_px(i: int) -> tuple[int, int]:
    """Pixel (col, row) of vertex ``i`` in the top-down diagram image."""
    x_m, y_m = VERTICES_M[i]
    col = int(round(x_m * 100.0 * _SCALE + _PADDING))
    row = int(round(y_m * 100.0 * _SCALE + _PADDING))
    return col, row


def landmark_diagram() -> np.ndarray:
    """Return a top-down pitch image with every vertex numbered.

    Draws ``draw_pitch(CONFIG)`` and, for each vertex ``i``, a filled red
    circle (BGR ``(0, 0, 255)``, radius 9) at the vertex pixel position with
    the number ``i`` in white (``FONT_HERSHEY_SIMPLEX``, scale 0.6, thickness
    2) offset by ``(+10, -10)``.

    Returns:
        (H,W,3) BGR uint8 image.
    """
    img = draw_pitch(CONFIG)
    for i in range(len(VERTICES_M)):
        col, row = _vertex_px(i)
        center = (col, row)
        cv2.circle(img, center, 9, _RED_BGR, -1)
        cv2.putText(
            img,
            str(i),
            (col + 10, row - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    return img


def with_manual_points(
    base: Keypoints | None,
    points: dict[int, tuple[float, float]],
    removed: set[int] = frozenset(),
) -> Keypoints:
    """Return a new ``Keypoints`` with manual overrides applied.

    Starts from a copy of ``base`` (or zero ``xy`` / zero ``conf`` if ``base``
    is ``None``). For every ``i`` in ``removed`` the confidence is set to 0.
    For every ``i, (x, y)`` in ``points`` the coordinate is set to ``(x, y)``
    and the confidence to 1.0; ``points`` override ``removed`` (a point that is
    both removed and given ends with confidence 1 and the new coordinate).

    ``base`` is never mutated. Indices outside ``0..31`` raise ``ValueError``.
    The returned arrays are ``float64``.

    Args:
        base: detected keypoints to start from, or ``None``.
        points: manual coordinate overrides, keyed by vertex index.
        removed: vertex indices to zero out (confidence 0).

    Returns:
        A new ``Keypoints`` with the manual edits applied.
    """
    if base is None:
        xy = np.zeros((32, 2), dtype=np.float64)
        conf = np.zeros(32, dtype=np.float64)
    else:
        xy = np.array(base.xy, dtype=np.float64)
        conf = np.array(base.conf, dtype=np.float64)

    for i in removed:
        _check_index(i)
        conf[i] = 0.0

    for i, (x, y) in points.items():
        _check_index(i)
        xy[i] = (x, y)
        conf[i] = 1.0

    return Keypoints(xy=xy, conf=conf)


def _check_index(i: int) -> None:
    """Raise ``ValueError`` if ``i`` is not a valid vertex index (0..31)."""
    if not 0 <= i < len(VERTICES_M):
        raise ValueError(f"landmark index out of range 0..31: {i}")
