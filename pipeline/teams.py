"""Team split (SigLIP + UMAP + KMeans), goalkeeper team assignment and attack-direction inference.

Pure numpy helpers. Coordinates are in pitch metres: x along the length
[0, pitch_length] (goal lines at x=0 and x=pitch_length), y across. Team ids
are ints 0 or 1.
"""

import logging

import numpy as np
from sklearn.cluster import KMeans

from pipeline.types import FrameDetections

logger = logging.getLogger(__name__)

__all__ = [
    "NO_TEAM",
    "TeamSplitter",
    "assign_goalkeepers",
    "infer_attack_direction",
    "player_crops",
    "split_by_colour",
]

NO_TEAM = -1  # team id for referees, goalkeepers (assigned later from pitch positions) and the ball


def assign_goalkeepers(
    gk_xy: np.ndarray, outfield_xy: np.ndarray, outfield_team: np.ndarray
) -> np.ndarray:
    """Assign each goalkeeper to the nearest team's outfield centroid.

    Args:
        gk_xy: (G,2) goalkeeper positions in metres.
        outfield_xy: (N,2) outfield player positions in metres.
        outfield_team: (N,) team id (0 or 1) for each outfield player.

    Returns:
        (G,) int array of team ids. Each keeper gets the team whose outfield
        centroid (mean xy of that team's players) is nearest (Euclidean).

    Raises:
        ValueError: if both teams have no outfield players and G > 0.
    """
    gk_xy = np.asarray(gk_xy, dtype=np.float64).reshape(-1, 2)
    outfield_xy = np.asarray(outfield_xy, dtype=np.float64).reshape(-1, 2)
    outfield_team = np.asarray(outfield_team, dtype=np.int64).reshape(-1)

    g = gk_xy.shape[0]
    if g == 0:
        return np.empty((0,), dtype=np.int64)

    centroids: dict[int, np.ndarray] = {}
    for team in (0, 1):
        mask = outfield_team == team
        if mask.any():
            centroids[team] = outfield_xy[mask].mean(axis=0)

    if not centroids:
        raise ValueError("both teams have no outfield players")

    # Only one team has outfield players: every keeper belongs to it.
    if len(centroids) == 1:
        team = next(iter(centroids))
        return np.full(g, team, dtype=np.int64)

    c0 = centroids[0]
    c1 = centroids[1]
    d0 = np.linalg.norm(gk_xy - c0, axis=1)
    d1 = np.linalg.norm(gk_xy - c1, axis=1)
    return np.where(d0 <= d1, 0, 1).astype(np.int64)


def infer_attack_direction(
    def_outfield_xy: np.ndarray,
    def_gk_xy: np.ndarray | None,
    pitch_length: float,
) -> tuple[int, str]:
    """Infer which goal line the attacking team is attacking.

    The defending team guards the goal nearest to it, so the attackers attack
    towards that goal. Returns ``(dir, basis)`` where ``dir`` is +1 if the
    attack is towards x=pitch_length, -1 if towards x=0.

    Args:
        def_outfield_xy: (N,2) defending team's outfield positions.
        def_gk_xy: (2,) or (1,2) defending goalkeeper position, or None.
        pitch_length: pitch length in metres.

    Returns:
        ``(dir, basis)``. If a goalkeeper is present, its side decides
        (basis "defending_goalkeeper"); otherwise the defending team's mean x
        decides (basis "defending_team_mean_x"). Exactly at the halfway line
        falls to -1 (strict >).

    Raises:
        ValueError: if no goalkeeper and no defending outfield players.
    """
    half = float(pitch_length) / 2.0

    if def_gk_xy is not None:
        gk = np.asarray(def_gk_xy, dtype=np.float64).reshape(-1, 2)
        d = 1 if gk[0, 0] > half else -1
        return (d, "defending_goalkeeper")

    outfield = np.asarray(def_outfield_xy, dtype=np.float64).reshape(-1, 2)
    if outfield.shape[0] == 0:
        raise ValueError("no goalkeeper and no defending outfield players")

    mean_x = outfield[:, 0].mean()
    d = 1 if mean_x > half else -1
    return (d, "defending_team_mean_x")


MIN_FIT_CROPS = 20  # UMAP needs more samples than its 15 neighbours; sample crops from several frames


def player_crops(frame: np.ndarray, boxes: np.ndarray) -> list[np.ndarray]:
    """BGR crops of each xyxy box, clipped to the frame."""
    h, w = frame.shape[:2]
    crops = []
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=np.float64).reshape(-1, 4):
        x1, x2 = int(max(0, np.floor(x1))), int(min(w, np.ceil(x2)))
        y1, y2 = int(max(0, np.floor(y1))), int(min(h, np.ceil(y2)))
        crops.append(frame[y1:y2, x1:x2])
    return crops


class TeamSplitter:
    """Wraps sports' TeamClassifier: SigLIP embeddings on MPS, UMAP + KMeans on CPU, fixed seeds.

    Fit once per clip on outfield-player crops sampled across frames, then predict per frame. Cluster ids are
    arbitrary (0/1 may swap between fits); callers relate teams to the clicked attacker, never to a colour.
    """

    def __init__(self, device: str | None = None):
        import umap
        from sklearn.cluster import KMeans
        from sports.common.team import TeamClassifier

        from pipeline.device import get_device

        self._clf = TeamClassifier(device=device or get_device())
        self._clf.reducer = umap.UMAP(n_components=3, random_state=0)
        self._clf.cluster_model = KMeans(n_clusters=2, n_init=10, random_state=0)
        self.fitted = False

    def fit(self, frames: list[np.ndarray], detections: list[FrameDetections]) -> None:
        crops = [
            crop
            for frame, det in zip(frames, detections)
            for crop in player_crops(frame, _class_boxes(det, "player"))
            if crop.size
        ]
        if len(crops) < MIN_FIT_CROPS:
            raise ValueError(f"need at least {MIN_FIT_CROPS} player crops to fit teams, got {len(crops)}")
        logger.info("fitting team classifier on %d crops", len(crops))
        self._clf.fit(crops)
        self.fitted = True

    def predict(self, frame: np.ndarray, detections: FrameDetections) -> np.ndarray:
        """(N,) team id per detection: 0/1 for outfield players, NO_TEAM for everything else."""
        if not self.fitted:
            raise RuntimeError("TeamSplitter.fit must be called before predict")
        ids = np.full(len(detections.classes), NO_TEAM, dtype=np.int64)
        is_player = np.array([c == "player" for c in detections.classes], dtype=bool)
        if not is_player.any():
            return ids
        crops = player_crops(frame, detections.boxes[is_player])
        ok = np.array([c.size > 0 for c in crops], dtype=bool)
        player_ids = np.full(len(crops), NO_TEAM, dtype=np.int64)
        if ok.any():
            player_ids[ok] = self._clf.predict([c for c, keep in zip(crops, ok) if keep]).astype(np.int64)
        ids[is_player] = player_ids
        return ids


def split_by_colour(frame: np.ndarray, detections: FrameDetections) -> np.ndarray:
    """Single-frame fallback when there are too few crops to fit TeamSplitter: 2-means on shirt colour (Lab).

    Same output contract as TeamSplitter.predict.
    """
    import cv2

    ids = np.full(len(detections.classes), NO_TEAM, dtype=np.int64)
    is_player = np.array([c == "player" for c in detections.classes], dtype=bool)
    if is_player.sum() < 2:
        return ids
    colours = []
    for crop in player_crops(frame, detections.boxes[is_player]):
        h, w = crop.shape[:2]
        shirt = crop[int(0.2 * h) : max(int(0.45 * h), int(0.2 * h) + 1), w // 4 : max(3 * w // 4, w // 4 + 1)]
        lab = cv2.cvtColor(shirt, cv2.COLOR_BGR2LAB) if shirt.size else np.zeros((1, 1, 3), np.uint8)
        colours.append(lab.reshape(-1, 3).mean(axis=0))
    ids[is_player] = _two_teams(np.array(colours))
    return ids


OUTLIER_FRAC = 0.15  # a third colour group this small is a keeper/referee detected as "player", not a team
OUTLIER_SPREAD = 3.0  # ...but only if it is further than this many within-team spreads from both teams
OUTLIER_RATIO = 0.4  # ...and not clearly closer to one team (nearer distance <= this x the farther one)


def _two_teams(colours: np.ndarray) -> np.ndarray:
    """0/1 per row, or NO_TEAM for a small group whose colour matches neither team (3-means, smallest group)."""
    two = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(colours)
    if len(colours) < 5:
        return two
    three = KMeans(n_clusters=3, n_init=10, random_state=0).fit_predict(colours)
    sizes = np.bincount(three, minlength=3)
    small = int(np.argmin(sizes))
    if sizes[small] > max(1, round(OUTLIER_FRAC * len(colours))):
        return two
    teams = [c for c in range(3) if c != small]
    out = np.full(len(colours), NO_TEAM, dtype=np.int64)
    out[three == teams[0]], out[three == teams[1]] = 0, 1
    # A small group is only "neither team" if its colour is far from both teams relative to their own spread;
    # otherwise (e.g. a crop that overlaps another player) it joins the nearer team.
    centres = [colours[out == t].mean(axis=0) for t in (0, 1)]
    spreads = [np.linalg.norm(colours[out == t] - centres[t], axis=1).mean() + 1e-6 for t in (0, 1)]
    for i in np.flatnonzero(three == small):
        dist = [float(np.linalg.norm(colours[i] - centres[t])) for t in (0, 1)]
        near = int(np.argmin(dist))
        if dist[near] / spreads[near] <= OUTLIER_SPREAD or dist[near] <= OUTLIER_RATIO * dist[1 - near]:
            out[i] = near
    return out


def _class_boxes(det: FrameDetections, name: str) -> np.ndarray:
    keep = np.array([c == name for c in det.classes], dtype=bool)
    return det.boxes[keep] if keep.any() else np.empty((0, 4))
