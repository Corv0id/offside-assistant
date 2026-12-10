"""analyze_frame: one kick frame + a clicked receiver -> offside decision, uncertainty band and renderings."""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.calibrate import calibrate_single
from pipeline.offside import decide_offside
from pipeline.pitch import PITCH_LENGTH_M, PITCH_WIDTH_M, VERTICES_M

PENALTY_AREA_DEPTH_M = 16.5
from pipeline.project import GROUND_POINTS, image_to_pitch, pitch_to_image, select_player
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
TEAM_BGR = {0: (255, 191, 0), 1: (147, 20, 255)}  # same colours as the top-down view (#00BFFF, #FF1493)
NO_TEAM_BGR = (160, 160, 160)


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
    """Model pair shared by the CLI, app and tests.

    Pitch landmarks come from PnLCalib (trained on many broadcasts) when its weights are present, else from the
    YOLO pitch-keypoint model; OFFSIDE_PITCH_MODEL=yolo|pnlcalib forces one.
    """

    def __init__(self):
        import os

        from pipeline import pnlcalib
        from pipeline.detect import PitchKeypointDetector, PlayerDetector

        self.players = PlayerDetector()
        choice = os.environ.get("OFFSIDE_PITCH_MODEL", "pnlcalib" if pnlcalib.available() else "yolo")
        self.pitch = pnlcalib.PnLCalibDetector() if choice == "pnlcalib" else PitchKeypointDetector()
        logger.info("pitch landmarks: %s", type(self.pitch).__name__)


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
    check_lines: bool = True,
    defender_xy: tuple[float, float] | np.ndarray | None = None,
) -> AnalysisResult:
    """Decide whether the player at `click_xy` (pixels) is in an offside position at this frame.

    direction: "auto" (from the defending team's keeper, else its mean x), "screen_right" / "screen_left" (towards that
    side of the image, converted with the calibration), or +1 / -1 (attack towards x = length / x = 0).
    check_lines=False: landmarks confirmed by a person; the painted-line check is advisory and done by the caller.
    defender_xy: a click (pixels) on the player a person judges to be the second-last defender; overrides the automatic
    choice (team split, keeper rules). The ball line and the uncertainty band still apply.
    keypoints / detections / team_ids: inject precomputed values (e.g. a clip-fitted TeamSplitter's predictions);
    whatever is missing is computed with `detectors` (loaded on demand).
    """
    if keypoints is None or detections is None:
        detectors = detectors or Detectors()
        keypoints = keypoints if keypoints is not None else detectors.pitch.detect(frame)
        detections = detections if detections is not None else detectors.players.detect(frame)
    to_ground = GROUND_POINTS[ground_point]
    classes = np.array(detections.classes)
    calib = calibrate_single(frame, keypoints, check_lines=check_lines)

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
            frame_image=_frame_image(frame, calib, decision, detections, receiver, defenders, ids),
            calibration_image=draw_calibration_overlay(frame, calib),
            topdown_image=_topdown(pitch_xy, ids, classes, detections, decision, receiver),
        )

    if receiver is None:
        return result(_undecidable("no outfield player at the clicked point"))
    if calib.H_i2p is None:
        return result(_undecidable(f"calibration failed: {', '.join(calib.flags) or 'unknown'}"))

    pitch_xy = image_to_pitch(calib.H_i2p, to_ground(detections.boxes))
    attack_team = ids[receiver]
    if attack_team == NO_TEAM:
        return result(_undecidable("receiver's team unknown (shirt colour matches neither team)"), pitch_xy)
    # keeper candidates: detected goalkeepers, and players whose shirt matches neither team
    keeper_candidates = is_gk | (is_player & (ids == NO_TEAM))

    if direction == "auto":
        guess = ids.copy()
        outfield = is_player & (ids != NO_TEAM)
        if is_gk.any() and outfield.any():
            guess[is_gk] = assign_goalkeepers(pitch_xy[is_gk], pitch_xy[outfield], ids[outfield])
        opponents = np.flatnonzero((is_player | is_gk) & (guess != NO_TEAM) & (guess != attack_team))
        def_gk = opponents[is_gk[opponents]]
        try:
            attack_dir, basis = infer_attack_direction(
                pitch_xy[opponents[is_player[opponents]]], pitch_xy[def_gk[0]] if len(def_gk) else None, PITCH_LENGTH_M
            )
        except ValueError:
            return result(_undecidable("no defenders to infer the attack direction"), pitch_xy)
    elif direction in SCREEN_DIRECTIONS:
        attack_dir, basis = screen_to_pitch_direction(calib.H_p2i, frame.shape, direction), f"user ({direction})"
    else:
        attack_dir, basis = int(direction), "user"

    # A keeper candidate inside the defended penalty area is the defending keeper; elsewhere it is ignored.
    goal_x = PITCH_LENGTH_M if attack_dir == 1 else 0.0
    in_defended_box = np.abs(pitch_xy[:, 0] - goal_x) <= PENALTY_AREA_DEPTH_M
    ids[keeper_candidates] = NO_TEAM
    ids[keeper_candidates & in_defended_box] = 1 - attack_team
    defenders = np.flatnonzero((is_player | is_gk) & (ids != NO_TEAM) & (ids != attack_team))

    notes = []
    virtual_keeper = None
    if not (keeper_candidates & in_defended_box).any() and not _visible(calib.H_p2i, frame.shape, (goal_x, PITCH_WIDTH_M / 2)):
        virtual_keeper = np.array([[goal_x, PITCH_WIDTH_M / 2]])
        notes.append("goalkeeper out of view: assumed on the goal line")

    if defender_xy is not None:
        people = np.flatnonzero((is_player | is_gk) & (np.arange(len(classes)) != receiver))
        pick = select_player(detections.boxes[people], np.asarray(defender_xy, dtype=np.float64))
        if pick is None:
            return result(_undecidable("no player at the clicked second-last defender"), pitch_xy, defenders,
                          attack_dir, basis)
        chosen = int(people[pick])
        ids[chosen] = 1 - attack_team
        defenders = np.array([chosen])
        virtual_keeper = np.array([[goal_x, PITCH_WIDTH_M / 2]])  # someone deeper (the keeper): chosen is second-last
        notes = ["second-last defender chosen by the user"]

    ball, skipped = _pick_ball(classes, detections.confidences, pitch_xy)
    if skipped:
        notes.append("ball candidate on a painted spot ignored")

    margin = estimate_margin(
        frame,
        keypoints,
        detections.boxes[receiver],
        detections.boxes[defenders],
        None if ball is None else detections.boxes[ball],
        attack_dir,
        PITCH_LENGTH_M,
        ground_point=ground_point,
        fixed_defenders_m=virtual_keeper,
        **({} if n_samples is None else {"n_samples": n_samples}),
    )
    tol = tolerance_from(margin)
    defenders_xy = pitch_xy[defenders] if virtual_keeper is None else np.vstack([pitch_xy[defenders], virtual_keeper])
    decision = decide_offside(
        pitch_xy[receiver],
        None if ball is None else pitch_xy[ball],
        defenders_xy,
        attack_dir,
        PITCH_LENGTH_M,
        restart=restart,
        tolerance_m=tol,
    )
    decision = _with_detection_index(decision, defenders, tuple(notes))
    return result(decision, pitch_xy, defenders, attack_dir, basis, margin, tol)


SCREEN_DIRECTIONS = ("screen_right", "screen_left")


def screen_to_pitch_direction(H_p2i: np.ndarray, image_shape: tuple[int, ...], side: str) -> int:
    """Pitch attack direction (+1 towards x = length) for an attack towards the right/left of the screen.

    Which pitch goal is on the right of the screen depends on how the landmarks were named, so it is read from the
    calibration: step 1 m along +x from the pitch point under the image centre and see which way it moves on screen.
    """
    h, w = image_shape[:2]
    centre = image_to_pitch(np.linalg.inv(H_p2i), np.array([[w / 2, h / 2]]))[0]
    a, b = pitch_to_image(H_p2i, np.array([centre, centre + (1.0, 0.0)]))
    plus_x_is_right = b[0] > a[0]
    return 1 if plus_x_is_right == (side == "screen_right") else -1


def _undecidable(reason: str) -> OffsideDecision:
    return OffsideDecision(Verdict.UNDECIDABLE, None, None, None, None, None, (reason,))


def _with_detection_index(decision: OffsideDecision, defenders: np.ndarray, notes: tuple[str, ...]) -> OffsideDecision:
    """decide_offside indexes into the defenders it was given; report the index into detections instead
    (None for an assumed, unseen keeper), and add the notes to the reasons."""
    from dataclasses import replace

    i = decision.second_last_defender_idx
    idx = int(defenders[i]) if i is not None and i < len(defenders) else None
    return replace(decision, second_last_defender_idx=idx, reasons=decision.reasons + notes)


def _visible(H_p2i: np.ndarray, image_shape: tuple[int, ...], pitch_point: tuple[float, float]) -> bool:
    """Is this pitch point in front of the camera and inside the image?"""
    h, w = image_shape[:2]
    x, y = pitch_point
    if H_p2i[2] @ np.array([x, y, 1.0]) <= 0:
        return False
    u, v = pitch_to_image(H_p2i, np.array([[x, y]]))[0]
    return 0 <= u < w and 0 <= v < h


SPOTS_M = np.array([VERTICES_M[8], VERTICES_M[21], [PITCH_LENGTH_M / 2, PITCH_WIDTH_M / 2]])  # penalty + centre spots
BALL_SPOT_EXCLUSION_M = 1.0


def _pick_ball(classes: np.ndarray, confidences: np.ndarray, pitch_xy: np.ndarray) -> tuple[int | None, bool]:
    """Most confident ball detection that is not a painted spot (the detector mistakes them for the ball).

    Returns (index or None, whether a candidate on a spot was skipped).
    """
    balls = np.flatnonzero(classes == "ball")
    skipped = False
    for i in balls[np.argsort(-confidences[balls])]:
        if np.linalg.norm(SPOTS_M - pitch_xy[i], axis=1).min() > BALL_SPOT_EXCLUSION_M:
            return int(i), skipped
        skipped = True
    return None, skipped


def _frame_image(frame, calib, decision, detections, receiver, defenders, ids) -> np.ndarray:
    out = frame.copy()
    if calib.H_p2i is not None and decision.offside_line_x_m is not None:
        out = draw_offside_line(out, calib.H_p2i, decision.offside_line_x_m)
    # team of every player as a dot at the feet, so a wrong split or a missed defender is visible at a glance
    r = max(3, int(round(out.shape[1] / 220)))
    for i, cls in enumerate(detections.classes):
        if cls not in ("player", "goalkeeper"):
            continue
        x1, _, x2, y2 = detections.boxes[i]
        colour = TEAM_BGR.get(int(ids[i]), NO_TEAM_BGR)
        centre = (int(round((x1 + x2) / 2)), int(round(y2)))
        cv2.circle(out, centre, r, colour, -1)
        cv2.circle(out, centre, r, (0, 0, 0), 1)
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
    ball, _ = _pick_ball(classes, detections.confidences, pitch_xy)
    ball_xy = None if ball is None else pitch_xy[ball]
    highlight = int(np.flatnonzero(people == receiver)[0]) if receiver is not None and receiver in people else None
    return render_topdown(pitch_xy[people], ids[people], ball_xy, decision.offside_line_x_m, highlight)
