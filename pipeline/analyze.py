"""analyze_frame: one kick frame + a clicked receiver -> offside decision, uncertainty band and renderings."""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.calibrate import calibrate_single
from pipeline.offside import decide_offside
from pipeline.pitch import PITCH_LENGTH_M
from pipeline.project import GROUND_POINTS, image_to_pitch, select_player
from pipeline.render import draw_calibration_overlay, draw_offside_line, render_topdown
from pipeline.teams import NO_TEAM, assign_goalkeepers, infer_attack_direction, split_by_colour
from pipeline.types import Calibration, FrameDetections, Keypoints, MarginEstimate, OffsideDecision, Verdict
from pipeline.uncertainty import estimate_margin, tolerance_from

logger = logging.getLogger(__name__)

VERDICT_BGR = {
    Verdict.OFFSIDE: (0, 0, 220),
    Verdict.ONSIDE: (0, 170, 0),
    Verdict.TOO_CLOSE: (0, 165, 255),
    Verdict.NOT_APPLICABLE: (128, 128, 128),
    Verdict.UNDECIDABLE: (128, 128, 128),
}
RECEIVER_BGR = (0, 0, 255)
DEFENDER_BGR = (255, 128, 0)


@dataclass(frozen=True)
class AnalysisResult:
    decision: OffsideDecision
    calibration: Calibration
    detections: FrameDetections
    pitch_xy: np.ndarray | None  # (N,2) metres per detection; None if calibration failed
    team_ids: np.ndarray  # (N,) 0/1 per player or goalkeeper, NO_TEAM otherwise
    receiver_idx: int | None  # index into detections
    defender_idx: np.ndarray  # indices into detections of the receiver's opponents
    attack_dir: int | None
    direction_basis: str
    margin: MarginEstimate | None
    tolerance_m: float | None
    frame_image: np.ndarray  # BGR frame with offside line, receiver and second-last defender
    calibration_image: np.ndarray  # BGR calibration overlay
    topdown_image: np.ndarray  # BGR top-down view


class Detectors:
    """Lazily loaded model pair so tests and the app can share or inject them."""

    def __init__(self):
        from pipeline.detect import PitchKeypointDetector, PlayerDetector

        self.players = PlayerDetector()
        self.pitch = PitchKeypointDetector()


def analyze_frame(
    frame: np.ndarray,
    click_xy: tuple[float, float] | np.ndarray,
    *,
    direction: str | int = "auto",
    restart: str = "open_play",
    ground_point: str = "bottom_center",
    keypoints: Keypoints | None = None,
    detections: FrameDetections | None = None,
    detectors: Detectors | None = None,
    team_ids: np.ndarray | None = None,
    n_samples: int | None = None,
) -> AnalysisResult:
    """Decide whether the player at `click_xy` (pixels) is in an offside position at this frame.

    direction: "auto" (from the defending team's keeper, else its mean x), or +1 / -1 (attack towards x = length / x = 0).
    keypoints / detections / team_ids: inject precomputed values (e.g. a clip-fitted TeamSplitter's predictions);
    whatever is missing is computed with `detectors` (loaded on demand).
    """
    if keypoints is None or detections is None:
        detectors = detectors or Detectors()
        keypoints = keypoints if keypoints is not None else detectors.pitch.detect(frame)
        detections = detections if detections is not None else detectors.players.detect(frame)
    to_ground = GROUND_POINTS[ground_point]
    classes = np.array(detections.classes)
    calib = calibrate_single(frame, keypoints)

    is_player = classes == "player"
    is_gk = classes == "goalkeeper"
    candidates = np.flatnonzero(is_player)
    pick = select_player(detections.boxes[candidates], np.asarray(click_xy, dtype=np.float64))
    receiver = None if pick is None else int(candidates[pick])

    ids = np.full(len(classes), NO_TEAM, dtype=np.int64) if team_ids is None else np.asarray(team_ids).copy()
    if team_ids is None:
        ids = split_by_colour(frame, detections)

    def result(decision, pitch_xy=None, defenders=np.empty(0, int), attack_dir=None, basis="", margin=None, tol=None):
        return AnalysisResult(
            decision=decision,
            calibration=calib,
            detections=detections,
            pitch_xy=pitch_xy,
            team_ids=ids,
            receiver_idx=receiver,
            defender_idx=defenders,
            attack_dir=attack_dir,
            direction_basis=basis,
            margin=margin,
            tolerance_m=tol,
            frame_image=_frame_image(frame, calib, decision, detections, receiver, defenders),
            calibration_image=draw_calibration_overlay(frame, calib),
            topdown_image=_topdown(pitch_xy, ids, classes, detections, decision, receiver),
        )

    if receiver is None:
        return result(_undecidable("no outfield player at the clicked point"))
    if calib.H_i2p is None:
        return result(_undecidable(f"calibration failed: {', '.join(calib.flags) or 'unknown'}"))

    pitch_xy = image_to_pitch(calib.H_i2p, to_ground(detections.boxes))
    if is_gk.any():
        outfield = is_player & (ids != NO_TEAM)
        if outfield.any():
            ids[is_gk] = assign_goalkeepers(pitch_xy[is_gk], pitch_xy[outfield], ids[outfield])
    attack_team = ids[receiver]
    if attack_team == NO_TEAM:
        return result(_undecidable("receiver's team unknown"), pitch_xy)
    defenders = np.flatnonzero((is_player | is_gk) & (ids != NO_TEAM) & (ids != attack_team))

    if direction == "auto":
        def_gk = defenders[is_gk[defenders]]
        def_outfield = defenders[is_player[defenders]]
        try:
            attack_dir, basis = infer_attack_direction(
                pitch_xy[def_outfield], pitch_xy[def_gk[0]] if len(def_gk) else None, PITCH_LENGTH_M
            )
        except ValueError:
            return result(_undecidable("no defenders to infer the attack direction"), pitch_xy, defenders)
    else:
        attack_dir, basis = int(direction), "user"

    balls = np.flatnonzero(classes == "ball")
    ball = int(balls[np.argmax(detections.confidences[balls])]) if len(balls) else None

    margin = estimate_margin(
        frame,
        keypoints,
        detections.boxes[receiver],
        detections.boxes[defenders],
        None if ball is None else detections.boxes[ball],
        attack_dir,
        PITCH_LENGTH_M,
        ground_point=ground_point,
        **({} if n_samples is None else {"n_samples": n_samples}),
    )
    tol = tolerance_from(margin)
    decision = decide_offside(
        pitch_xy[receiver],
        None if ball is None else pitch_xy[ball],
        pitch_xy[defenders],
        attack_dir,
        PITCH_LENGTH_M,
        restart=restart,
        tolerance_m=tol,
    )
    if decision.second_last_defender_idx is not None:
        decision = _with_detection_index(decision, defenders)
    return result(decision, pitch_xy, defenders, attack_dir, basis, margin, tol)


def _undecidable(reason: str) -> OffsideDecision:
    return OffsideDecision(Verdict.UNDECIDABLE, None, None, None, None, None, (reason,))


def _with_detection_index(decision: OffsideDecision, defenders: np.ndarray) -> OffsideDecision:
    """decide_offside indexes into the defenders it was given; report the index into detections instead."""
    from dataclasses import replace

    return replace(decision, second_last_defender_idx=int(defenders[decision.second_last_defender_idx]))


def _frame_image(frame, calib, decision, detections, receiver, defenders) -> np.ndarray:
    out = frame.copy()
    if calib.H_p2i is not None and decision.offside_line_x_m is not None:
        out = draw_offside_line(out, calib.H_p2i, decision.offside_line_x_m)
    for idx, colour in ((decision.second_last_defender_idx, DEFENDER_BGR), (receiver, RECEIVER_BGR)):
        if idx is not None:
            x1, y1, x2, y2 = detections.boxes[idx].round().astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), colour, 3)
    text = decision.verdict.value.upper().replace("_", " ")
    if decision.margin_m is not None:
        text += f"  margin {decision.margin_m:+.2f} m"
    scale = max(0.45, out.shape[1] / 1920)  # 1.0 at 1080p, readable on 360-480p clips
    banner = int(44 * scale)
    cv2.rectangle(out, (0, 0), (out.shape[1], banner), VERDICT_BGR[decision.verdict], -1)
    cv2.putText(out, text, (int(12 * scale), int(31 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                max(1, int(round(2 * scale))))
    return out


def _topdown(pitch_xy, ids, classes, detections, decision, receiver) -> np.ndarray:
    if pitch_xy is None:
        return render_topdown(np.empty((0, 2)), np.empty(0, int), None, None, None)
    people = np.flatnonzero(np.isin(classes, ["player", "goalkeeper", "referee"]))
    balls = np.flatnonzero(classes == "ball")
    ball_xy = pitch_xy[balls[np.argmax(detections.confidences[balls])]] if len(balls) else None
    highlight = int(np.flatnonzero(people == receiver)[0]) if receiver is not None and receiver in people else None
    return render_topdown(pitch_xy[people], ids[people], ball_xy, decision.offside_line_x_m, highlight)
