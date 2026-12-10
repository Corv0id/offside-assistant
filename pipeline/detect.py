"""YOLO wrappers: players/goalkeepers/referees/ball, and the 32 pitch keypoints."""

import logging
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from pipeline.device import get_device
from pipeline.types import FrameDetections, Keypoints

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
PLAYER_WEIGHTS = MODELS_DIR / "yolo-football-player-detection.pt"
PITCH_WEIGHTS = MODELS_DIR / "yolo-football-pitch-detection.pt"
N_KEYPOINTS = 32

PLAYER_CONF = 0.3
PITCH_CONF = 0.3
IMGSZ = 1280  # players are small in wide broadcast shots; 640 misses distant ones


def _load(weights: Path) -> YOLO:
    if not weights.exists():
        raise FileNotFoundError(f"{weights} missing: run `uv run python scripts/fetch_models.py`")
    return YOLO(str(weights))


class PlayerDetector:
    def __init__(self, weights: Path = PLAYER_WEIGHTS, conf: float = PLAYER_CONF, imgsz: int = IMGSZ):
        self.model = _load(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = get_device()

    def detect(self, frame: np.ndarray) -> FrameDetections:
        """Detections on a BGR frame; classes are the model's names (player, goalkeeper, referee, ball)."""
        # agnostic NMS: one box, one class (the model otherwise reports a referee also as a "player", who then joins a team)
        result = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False,
                                    agnostic_nms=True)[0]
        boxes = result.boxes
        names = result.names
        return FrameDetections(
            boxes=boxes.xyxy.cpu().numpy().astype(np.float64).reshape(-1, 4),
            classes=tuple(names[int(c)] for c in boxes.cls.cpu().numpy()),
            confidences=boxes.conf.cpu().numpy().astype(np.float64),
        )


class PitchKeypointDetector:
    def __init__(self, weights: Path = PITCH_WEIGHTS, conf: float = PITCH_CONF):
        self.model = _load(weights)
        self.conf = conf
        self.device = get_device()

    def detect(self, frame: np.ndarray) -> Keypoints:
        """Keypoints of the most confident pitch instance; all-zero confidences when no pitch is found."""
        result = self.model.predict(frame, conf=self.conf, device=self.device, verbose=False)[0]
        if result.keypoints is None or len(result.boxes) == 0:
            logger.warning("no pitch detected in frame")
            return Keypoints(xy=np.zeros((N_KEYPOINTS, 2)), conf=np.zeros(N_KEYPOINTS))
        best = int(result.boxes.conf.argmax())
        data = result.keypoints.data[best].cpu().numpy().astype(np.float64)
        return Keypoints(xy=data[:, :2].copy(), conf=data[:, 2].copy())
