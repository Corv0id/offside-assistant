"""Download model weights into models/ and a few sample frames into data/samples/."""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
SAMPLES_DIR = ROOT / "data" / "samples"

MODELS = {
    "player": ("martinjolif/yolo-football-player-detection", "yolo-football-player-detection.pt"),
    "pitch": ("martinjolif/yolo-football-pitch-detection", "yolo-football-pitch-detection.pt"),
}

# PnLCalib camera calibration (code in third_party/pnlcalib, GPL-2.0+); weights CC BY 4.0, ~265 MB each
PNLCALIB_URL = "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/{}"
PNLCALIB_WEIGHTS = ("SV_kp", "SV_lines")

SAMPLES_REPO = "martinjolif/football-pitch-detection"
SAMPLES_PREFIX = "data/test/images/"


def fetch_models() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for repo_id, filename in MODELS.values():
        dest = MODELS_DIR / filename
        if dest.exists():
            print(f"have {dest.relative_to(ROOT)}")
            continue
        cached = hf_hub_download(repo_id=repo_id, filename=filename)
        shutil.copy(cached, dest)
        print(f"fetched {dest.relative_to(ROOT)}")


def fetch_pnlcalib() -> None:
    import urllib.request

    dest_dir = MODELS_DIR / "pnlcalib"
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in PNLCALIB_WEIGHTS:
        dest = dest_dir / name
        if dest.exists():
            print(f"have {dest.relative_to(ROOT)}")
            continue
        part = dest.with_suffix(".part")
        urllib.request.urlretrieve(PNLCALIB_URL.format(name), part)
        part.rename(dest)
        print(f"fetched {dest.relative_to(ROOT)}")


def fetch_samples(n: int) -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        f
        for f in HfApi().list_repo_files(SAMPLES_REPO, repo_type="dataset")
        if f.startswith(SAMPLES_PREFIX) and f.endswith(".jpg")
    )
    for i, f in enumerate(files[:n]):
        dest = SAMPLES_DIR / f"sample_{i:02d}.jpg"
        if dest.exists():
            continue
        cached = hf_hub_download(repo_id=SAMPLES_REPO, filename=f, repo_type="dataset")
        shutil.copy(cached, dest)
    print(f"{min(n, len(files))} sample frames in {SAMPLES_DIR.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    fetch_models()
    fetch_pnlcalib()
    fetch_samples(args.samples)


if __name__ == "__main__":
    main()
