"""Offside visualizations.

Two renderers:

* :func:`draw_offside_line` overlays the offside line on a broadcast frame. The
  line is the pitch-space vertical ``x = line_x_m`` (from ``y = 0`` to
  ``y = PITCH_WIDTH_M``) projected through ``H_p2i`` and clipped to the image.
  The input frame is never mutated; a copy is returned.

* :func:`render_topdown` draws a top-down (bird's-eye) pitch view of the
  players, ball and offside line using the ``sports`` annotators. Pitch inputs
  are in metres; they are converted to centimetres (x100) here, which is the
  only place the metre->cm conversion happens.

Nothing in this module prints.
"""

import cv2
import numpy as np
import supervision as sv

from pipeline.pitch import CONFIG, PITCH_WIDTH_M
from pipeline.pitch import VERTICES_M
from pipeline.project import pitch_to_image
from pipeline.types import CalibStatus, Calibration
from sports.annotators.soccer import (
    draw_paths_on_pitch,
    draw_pitch,
    draw_points_on_pitch,
)

__all__ = [
    "OFFSIDE_LINE_BGR",
    "TEAM_COLORS",
    "OTHER_COLOR",
    "BALL_COLOR",
    "HIGHLIGHT_COLOR",
    "draw_offside_line",
    "render_topdown",
    "draw_calibration_overlay",
]

# OpenCV BGR colours.
OFFSIDE_LINE_BGR = (0, 255, 255)  # yellow

# Hex colours for the top-down view (converted to supervision.Color on use).
TEAM_COLORS = {0: "#00BFFF", 1: "#FF1493"}
OTHER_COLOR = "#FFD700"  # any team id not in TEAM_COLORS (e.g. -1 referees)
BALL_COLOR = "#FFFFFF"
HIGHLIGHT_COLOR = "#FF0000"

# The offside line spans the full pitch width; in cm for the sports API.
_PITCH_WIDTH_CM = float(CONFIG.width)


def draw_offside_line(
    frame: np.ndarray,
    H_p2i: np.ndarray,
    line_x_m: float,
    color: tuple[int, int, int] = OFFSIDE_LINE_BGR,
    thickness: int = 3,
) -> np.ndarray:
    """Draw the offside line on a copy of ``frame`` and return it.

    The line is the pitch-space segment from ``(line_x_m, 0)`` to
    ``(line_x_m, PITCH_WIDTH_M)``, projected to image pixels via ``H_p2i`` and
    clipped to the image bounds. If the clipped segment does not intersect the
    image, an unmodified copy of ``frame`` is returned.

    Args:
        frame: (H,W,3) BGR uint8 image. Not modified.
        H_p2i: (3,3) homography mapping pitch metres -> image pixels.
        line_x_m: offside line position along the pitch length (metres).
        color: BGR colour of the line.
        thickness: line thickness in pixels.

    Returns:
        (H,W,3) uint8 image with the line drawn.
    """
    out = np.asarray(frame).copy()
    h, w = out.shape[:2]

    pts = pitch_to_image(H_p2i, np.array([[line_x_m, 0.0], [line_x_m, PITCH_WIDTH_M]]))
    p1 = (int(round(pts[0, 0])), int(round(pts[0, 1])))
    p2 = (int(round(pts[1, 0])), int(round(pts[1, 1])))

    ok, p1, p2 = cv2.clipLine((0, 0, w, h), p1, p2)
    if not ok:
        return out

    cv2.line(out, p1, p2, color, thickness)
    return out


def render_topdown(
    xy_m: np.ndarray,
    team_ids: np.ndarray,
    ball_m: np.ndarray | None,
    line_x_m: float | None,
    highlight_idx: int | None,
) -> np.ndarray:
    """Render a top-down pitch view of players, ball and offside line.

    Args:
        xy_m: (N,2) player positions in pitch metres (N may be 0).
        team_ids: (N,) team id per player.
        ball_m: (2,) ball position in metres, or ``None``.
        line_x_m: offside line x in metres, or ``None`` (no line).
        highlight_idx: index of a player to highlight (drawn first, larger),
            or ``None``.

    Returns:
        (H,W,3) uint8 image of the pitch with everything drawn on it.
    """
    xy_cm = np.asarray(xy_m, dtype=np.float64).reshape(-1, 2) * 100.0
    team_ids = np.asarray(team_ids).reshape(-1)

    pitch = draw_pitch(CONFIG)

    if line_x_m is not None:
        x_cm = float(line_x_m) * 100.0
        path = np.array([[x_cm, 0.0], [x_cm, _PITCH_WIDTH_CM]])
        pitch = draw_paths_on_pitch(
            CONFIG, [path], color=sv.Color.from_hex("#FFFF00"), thickness=3, pitch=pitch
        )

    if highlight_idx is not None:
        i = int(highlight_idx)
        if 0 <= i < xy_cm.shape[0]:
            hl = sv.Color.from_hex(HIGHLIGHT_COLOR)
            pitch = draw_points_on_pitch(
                CONFIG,
                xy_cm[i : i + 1],
                face_color=hl,
                edge_color=hl,
                radius=16,
                pitch=pitch,
            )

    for tid in np.unique(team_ids):
        hex_color = TEAM_COLORS.get(int(tid), OTHER_COLOR)
        color = sv.Color.from_hex(hex_color)
        pts = xy_cm[team_ids == tid]
        if pts.shape[0] == 0:
            continue
        pitch = draw_points_on_pitch(
            CONFIG, pts, face_color=color, edge_color=color, radius=10, pitch=pitch
        )

    if ball_m is not None:
        ball_cm = np.asarray(ball_m, dtype=np.float64).reshape(1, 2) * 100.0
        bc = sv.Color.from_hex(BALL_COLOR)
        pitch = draw_points_on_pitch(
            CONFIG, ball_cm, face_color=bc, edge_color=bc, radius=6, pitch=pitch
        )

    return pitch


# BGR colours for the calibration overlay.
_MAGENTA_BGR = (255, 0, 255)
_KEYPOINT_INLIER_BGR = (0, 255, 0)
_KEYPOINT_OUTLIER_BGR = (0, 0, 255)
_BANNER_COLORS = {
    CalibStatus.OK: (0, 160, 0),
    CalibStatus.REUSED: (0, 165, 255),
    CalibStatus.FAILED: (0, 0, 200),
}


def draw_calibration_overlay(
    frame: np.ndarray, calib: Calibration
) -> np.ndarray:
    """Draw a calibration overlay on a copy of ``frame`` and return it.

    Projects every edge in ``CONFIG.edges`` through ``calib.H_p2i`` (when it
    is not ``None``) and draws the visible segments in magenta, so a bad
    homography is obvious at a glance. Also draws the detected keypoints
    (filled green circles for inliers, red outline circles for
    non-inliers with confidence >= 0.5) and a status banner across the top
    of the frame (green for OK, amber for REUSED, red for FAILED) listing
    the status, the reprojection error and the flags.

    The input frame is never mutated.

    Args:
        frame: (H,W,3) BGR uint8 image. Not modified.
        calib: calibration result to visualise.

    Returns:
        (H,W,3) uint8 image with the overlay drawn.
    """
    out = np.asarray(frame).copy()
    h, w = out.shape[:2]

    if calib.H_p2i is not None:
        for i, j in CONFIG.edges:
            pts = pitch_to_image(
                calib.H_p2i, np.array([VERTICES_M[i - 1], VERTICES_M[j - 1]])
            )
            if not np.isfinite(pts).all():
                continue
            p1 = (int(round(pts[0, 0])), int(round(pts[0, 1])))
            p2 = (int(round(pts[1, 0])), int(round(pts[1, 1])))
            ok, p1, p2 = cv2.clipLine((0, 0, w, h), p1, p2)
            if ok:
                cv2.line(out, p1, p2, _MAGENTA_BGR, 2)

    xy = np.asarray(calib.keypoints.xy, dtype=np.float64)
    conf = np.asarray(calib.keypoints.conf, dtype=np.float64)
    inlier = np.asarray(calib.inlier_mask, dtype=bool)
    for k in range(xy.shape[0]):
        if not np.isfinite(xy[k]).all():
            continue
        center = (int(round(xy[k, 0])), int(round(xy[k, 1])))
        if inlier[k]:
            cv2.circle(out, center, 6, _KEYPOINT_INLIER_BGR, -1)
        elif conf[k] >= 0.5:
            cv2.circle(out, center, 6, _KEYPOINT_OUTLIER_BGR, 2)

    cv2.rectangle(out, (0, 0), (w - 1, 39), _BANNER_COLORS[calib.status], -1)
    reproj = calib.reproj_error_px
    reproj_txt = "n/a" if np.isnan(reproj) else f"{reproj:.1f}px"
    text = (
        f"{calib.status.value} | reproj {reproj_txt} "
        f"| {', '.join(calib.flags) or 'no flags'}"
    )
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out
