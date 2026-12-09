import numpy as np
from sports.configs.soccer import SoccerPitchConfiguration

CONFIG = SoccerPitchConfiguration()

PITCH_LENGTH_M: float = CONFIG.length / 100.0
PITCH_WIDTH_M: float = CONFIG.width / 100.0
VERTICES_M: np.ndarray = np.asarray(CONFIG.vertices, dtype=np.float64) / 100.0
