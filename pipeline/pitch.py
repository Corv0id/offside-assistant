import numpy as np
from sports.configs.soccer import SoccerPitchConfiguration

# Real pitch markings (Laws of the Game) on a UEFA-recommended 105 x 68 m pitch, in cm as the sports API expects.
# The library defaults (120 x 70 m, 20.15 m deep penalty area) are not to scale: a homography cannot fit
# penalty-area and halfway-line keypoints of a real pitch at the same time, so RANSAC rejects half of them.
# Vertex order (and therefore keypoint order) is unchanged; only the dimensions differ.
CONFIG = SoccerPitchConfiguration(
    width=6800,
    length=10500,
    penalty_box_width=4032,
    penalty_box_length=1650,
    goal_box_width=1832,
    goal_box_length=550,
    centre_circle_radius=915,
    penalty_spot_distance=1100,
)

PITCH_LENGTH_M: float = CONFIG.length / 100.0
PITCH_WIDTH_M: float = CONFIG.width / 100.0
VERTICES_M: np.ndarray = np.asarray(CONFIG.vertices, dtype=np.float64) / 100.0
