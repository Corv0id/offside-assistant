"""Run the demo situations in eval/situations.json and report agreement with the expected calls.

Each situation is reproducible without the UI: clip, kick frame, receiver click, direction, restart and the pitch
landmarks used for calibration (as recorded by the app's "Annotation" line). Clips live in data/clips/.

    uv run python scripts/run_examples.py
"""

import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.analyze import Detectors, analyze_frame  # noqa: E402
from pipeline.landmarks import with_manual_points  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "clips"
OUT = ROOT / "out" / "examples"


def read_frame(path: Path, index: int):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main() -> int:
    situations = json.loads((ROOT / "eval" / "situations.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    detectors = None
    agree = judged = 0
    print(f"{'clip':<22}{'expected':<28}{'verdict':<20}{'margin':>14}  calibration")
    print("(the band includes keypoint, detector-box and ~0.2 m body-extent uncertainty)")
    for s in situations:
        expected = "/".join(s["expected"])
        if s.get("kick_frame") is None or s.get("click") is None or not s.get("landmarks"):
            print(f"{s['clip']:<22}{expected:<28}{'(needs annotation)':<20}")
            continue
        frame = read_frame(CLIPS / s["clip"], int(s["kick_frame"]))
        if frame is None:
            print(f"{s['clip']:<22}{expected:<28}{'(frame unreadable)':<20}")
            continue
        detectors = detectors or Detectors()
        landmarks = {int(i): tuple(xy) for i, xy in s["landmarks"].items()}
        keypoints = with_manual_points(None, landmarks)
        r = analyze_frame(frame, tuple(s["click"]), direction=s.get("direction", "auto"),
                          restart=s.get("restart", "open_play"), keypoints=keypoints, detectors=detectors,
                          check_lines=False,  # landmarks confirmed by a person
                          defender_xy=s.get("defender_click"))
        verdict = r.decision.verdict.value
        judged += 1
        agree += verdict in s["expected"]
        margin = "" if r.decision.margin_m is None else f"{r.decision.margin_m:+.2f}±{r.tolerance_m:.2f} m"
        if verdict == "too_close_to_call" and r.margin is not None and r.margin.n_valid:
            margin += f" (P offside {r.margin.p_beyond:.0%})"
        mark = "✓" if verdict in s["expected"] else "✗"
        c = r.calibration
        print(f"{s['clip']:<22}{expected:<28}{mark} {verdict:<18}{margin:>14}  {c.status.value} {c.reproj_error_px:.1f}px "
              f"{','.join(c.flags)}")
        stem = Path(s["clip"]).stem.replace(" ", "_")
        for name, image in (("frame", r.frame_image), ("topdown", r.topdown_image), ("calibration", r.calibration_image)):
            cv2.imwrite(str(OUT / f"{stem}_{name}.jpg"), image)
    print(f"\nagreement: {agree}/{judged} annotated situations ({len(situations) - judged} still need annotation)")
    print(f"images: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
