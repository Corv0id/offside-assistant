from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline.teams import NO_TEAM, player_crops

SAMPLES = sorted((Path(__file__).resolve().parent.parent / "data" / "samples").glob("*.jpg"))


def test_player_crops_clip_to_frame():
    frame = np.zeros((100, 200, 3), np.uint8)
    crops = player_crops(frame, np.array([[-10.0, 20.0, 30.0, 60.0], [190.0, 90.0, 230.0, 130.0]]))
    assert crops[0].shape == (40, 30, 3)
    assert crops[1].shape == (10, 10, 3)


@pytest.mark.slow
def test_split_matches_jersey_colours():
    from pipeline.detect import PlayerDetector
    from pipeline.teams import TeamSplitter, split_by_colour

    # The classifier is fitted per clip, i.e. per match: samples 00-03 come from one match (04 and 05 from two others).
    frames = [cv2.imread(str(p)) for p in SAMPLES[:4]]
    detector = PlayerDetector()
    detections = [detector.detect(f) for f in frames]
    splitter = TeamSplitter()
    splitter.fit(frames, detections)

    for frame, det in zip(frames, detections):
        ids = splitter.predict(frame, det)
        players = np.array([c == "player" for c in det.classes])
        assert ids.shape == (len(det.classes),)
        assert np.all(ids[~players] == NO_TEAM)  # referees, keepers and ball are not split here
        team_ids = ids[players]
        assert set(team_ids.tolist()) <= {0, 1}
        assert min((team_ids == 0).sum(), (team_ids == 1).sum()) >= 3

        # Reference: the shirt-colour split. Agreement up to label swap must be high.
        ref = split_by_colour(frame, det)[players]
        agreement = max((ref == team_ids).mean(), (ref != team_ids).mean())
        assert agreement >= 0.85, agreement


def test_predict_before_fit_raises():
    pytest.importorskip("umap")
    from pipeline.teams import TeamSplitter

    splitter = TeamSplitter.__new__(TeamSplitter)  # skip loading SigLIP
    splitter.fitted = False
    with pytest.raises(RuntimeError):
        splitter.predict(np.zeros((10, 10, 3), np.uint8), None)
