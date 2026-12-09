"""Write calibration overlays for sample frames (or a video) to out/ and print the metrics behind each threshold.

    uv run python scripts/inspect_calibration.py                      # data/samples/*.jpg
    uv run python scripts/inspect_calibration.py --video clip.mp4 --every 10
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import calibrate  # noqa: E402
from pipeline.calibrate import Calibrator, calibrate_single, normalized_condition, select_correspondences  # noqa: E402
from pipeline.detect import PitchKeypointDetector  # noqa: E402
from pipeline.render import draw_calibration_overlay  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def frames_from(args) -> list[tuple[str, np.ndarray]]:
    if args.video:
        cap = cv2.VideoCapture(args.video)
        frames, i = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.every == 0:
                frames.append((f"{Path(args.video).stem}_{i:05d}", frame))
            i += 1
        return frames
    paths = sorted(Path(p) for p in args.frames) if args.frames else sorted((ROOT / "data" / "samples").glob("*.jpg"))
    return [(p.stem, cv2.imread(str(p))) for p in paths]


def metrics(frame: np.ndarray, kps) -> dict[str, float]:
    """Raw values compared against each calibration threshold (nan where not computable)."""
    img, pitch, mask = select_correspondences(kps)
    out = {"n_kp": int(mask.sum()), "spread": np.nan, "hull": np.nan, "cond": np.nan}
    if mask.sum() >= 3:
        s = np.linalg.svd(img - img.mean(axis=0), compute_uv=False)
        out["spread"] = s[1] / s[0]
        out["hull"] = cv2.contourArea(cv2.convexHull(img.astype(np.float32))) / (frame.shape[0] * frame.shape[1])
    H, _, inl, _ = calibrate.fit_homography(img, pitch)
    if H is not None:
        out["cond"] = normalized_condition(H, img[inl], pitch[inl])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames", nargs="*", help="image files (default: data/samples/*.jpg)")
    parser.add_argument("--video")
    parser.add_argument("--every", type=int, default=10, help="video frame step")
    parser.add_argument("--out", default=str(ROOT / "out" / "calibration"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detector = PitchKeypointDetector()
    sequential = Calibrator() if args.video else None
    print(f"{'frame':<22}{'status':<18}{'kp':>4}{'inl':>5}{'reproj':>8}{'spread':>8}{'hull':>7}{'cond':>10}  flags")
    for name, frame in frames_from(args):
        kps = detector.detect(frame)
        calib = sequential.calibrate(frame, kps) if sequential else calibrate_single(frame, kps)
        m = metrics(frame, kps)
        print(
            f"{name[:21]:<22}{calib.status.value:<18}{m['n_kp']:>4}{int(calib.inlier_mask.sum()):>5}"
            f"{calib.reproj_error_px:>8.2f}{m['spread']:>8.2f}{m['hull']:>7.2f}{m['cond']:>10.1f}  {','.join(calib.flags)}"
        )
        cv2.imwrite(str(out_dir / f"{name}.jpg"), draw_calibration_overlay(frame, calib))
    print(
        f"thresholds: spread<{calibrate.MIN_SPREAD_RATIO} hull<{calibrate.MIN_HULL_AREA_FRAC} "
        f"cond>{calibrate.MAX_NORM_COND:g} reproj>{calibrate.MAX_REPROJ_PX}  -> overlays in {out_dir}"
    )


if __name__ == "__main__":
    main()
