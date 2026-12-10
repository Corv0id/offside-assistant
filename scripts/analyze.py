"""Analyze one kick frame: is the clicked receiver in an offside position?

    uv run python scripts/analyze.py data/samples/sample_00.jpg --click 1320 340
    uv run python scripts/analyze.py clip.mp4 --frame 125 --click 900 410 --direction -1
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.analyze import analyze_frame  # noqa: E402
from pipeline.project import GROUND_POINTS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def read_frame(path: str, index: int):
    if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        frame = cv2.imread(path)
    else:
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        frame = frame if ok else None
    if frame is None:
        sys.exit(f"could not read frame {index} of {path}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="image or video file")
    parser.add_argument("--frame", type=int, default=0, help="kick frame index (videos)")
    parser.add_argument("--click", type=float, nargs=2, required=True, metavar=("X", "Y"), help="receiver, pixels")
    parser.add_argument("--direction", default="auto", choices=["auto", "+1", "-1"])
    parser.add_argument("--restart", default="open_play", choices=["open_play", "goal_kick", "throw_in", "corner_kick"])
    parser.add_argument("--ground-point", default="bottom_center", choices=sorted(GROUND_POINTS))
    parser.add_argument("--out", default=str(ROOT / "out" / "analyze"))
    args = parser.parse_args()

    frame = read_frame(args.source, args.frame)
    r = analyze_frame(
        frame,
        tuple(args.click),
        direction=args.direction if args.direction == "auto" else int(args.direction),
        restart=args.restart,
        ground_point=args.ground_point,
    )
    d, c = r.decision, r.calibration
    print(f"verdict: {d.verdict.value}")
    if d.margin_m is not None:
        band = f" ± {r.tolerance_m:.2f} m band" if r.tolerance_m is not None else ""
        print(f"margin:  {d.margin_m:+.2f} m{band} (>0 = beyond the line)")
    if r.margin is not None:
        print(f"monte carlo: mean {r.margin.mean_m:+.2f} m, std {r.margin.std_m:.3f} m over {r.margin.n_valid} samples")
    print(f"attack direction: {r.attack_dir} ({r.direction_basis or 'n/a'})")
    print(f"calibration: {c.status.value}, reproj {c.reproj_error_px:.2f} px, flags: {', '.join(c.flags) or 'none'}")
    if d.reasons:
        print(f"reasons: {'; '.join(d.reasons)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.source).stem}_{args.frame}"
    for name, image in (("frame", r.frame_image), ("calibration", r.calibration_image), ("topdown", r.topdown_image)):
        cv2.imwrite(str(out / f"{stem}_{name}.jpg"), image)
    print(f"images: {out}/{stem}_*.jpg")


if __name__ == "__main__":
    main()
