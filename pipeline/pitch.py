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

# The keypoint dataset labels vertices 10, 11, 18, 19 where the penalty arc meets the penalty-area front edge (a painted
# intersection), not at the goal-area width as the library places them. Held-out residuals on the samples drop from
# 15-40 px to 3-8 px with this. They stay on the same front edge, so drawn pitch lines are unchanged.
_ARC_HALF_CHORD_M = float(np.sqrt((CONFIG.centre_circle_radius / 100.0) ** 2
                                  - ((CONFIG.penalty_box_length - CONFIG.penalty_spot_distance) / 100.0) ** 2))
VERTICES_M[[10, 18], 1] = PITCH_WIDTH_M / 2 - _ARC_HALF_CHORD_M
VERTICES_M[[11, 19], 1] = PITCH_WIDTH_M / 2 + _ARC_HALF_CHORD_M
