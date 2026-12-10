from dataclasses import dataclass
from enum import Enum

import numpy as np


@dataclass(frozen=True)
class FrameDetections:
    boxes: np.ndarray  # (N,4) float xyxy, pixels
    classes: tuple[str, ...]  # each in {"player","goalkeeper","referee","ball"}
    confidences: np.ndarray  # (N,)


@dataclass(frozen=True)
class Keypoints:
    xy: np.ndarray  # (32,2) pixels; index i <-> pitch.VERTICES_M[i]
    conf: np.ndarray  # (32,)


class CalibStatus(str, Enum):
    OK = "ok"
    REUSED = "reused_last_good"
    FAILED = "failed"


@dataclass(frozen=True)
class Calibration:
    H_p2i: np.ndarray | None
    H_i2p: np.ndarray | None
    status: CalibStatus
    flags: tuple[str, ...]
    keypoints: Keypoints
    inlier_mask: np.ndarray  # (32,) bool
    reproj_error_px: float  # mean over inliers; nan if none


class Verdict(str, Enum):
    OFFSIDE = "offside"
    ONSIDE = "onside"
    TOO_CLOSE = "too_close_to_call"
    NOT_APPLICABLE = "not_applicable"
    UNDECIDABLE = "undecidable"


@dataclass(frozen=True)
class OffsideDecision:
    verdict: Verdict
    offside_line_x_m: float | None
    defender_line_x_m: float | None
    ball_line_x_m: float | None
    second_last_defender_idx: int | None
    margin_m: float | None  # attacker depth minus governing depth; >0 means beyond the line
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class MarginEstimate:
    mean_m: float
    std_m: float
    n_valid: int
    p_beyond: float = float("nan")  # fraction of samples with the attacker beyond the line (margin > 0)
