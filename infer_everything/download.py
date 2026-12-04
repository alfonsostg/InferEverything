"""Download every pretrained model the app uses into ./models.

Run once with:  uv run python -m infer_everything.download
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from .paths import MODELS_DIR

URLS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx"
    ),
    "enet_b0_8_va_mtl.onnx": (
        "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/models/"
        "affectnet_emotions/onnx/enet_b0_8_va_mtl.onnx"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
        "float16/latest/face_landmarker.task"
    ),
}

# The FairFace README links a Google Drive folder that returned 404 in December 2026.
# A Hugging Face mirror holds the same file. It is loaded with weights_only=True,
# so a tampered file cannot run code, and its keys are checked against ResNet-34.
FAIRFACE_REPO = "anning01/fairface"
FAIRFACE_FILE = "res34_fair_align_multi_7_20190809.pt"
FAIRFACE_SHA256 = "37f2e74c0e7da196f8edd7dae0c88cffdbef7923beebebcc27381f0ad0fdb2c1"

MIVOLO_REPO = "iitolstykh/mivolo_v2"
CLIP_REPO = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"
CLIP_DIR = "clip-vit-b32-laion2b"
POSE_MODEL = "yolo11s-pose.pt"


def _fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"  ok   {dest.name}")
        return
    print(f"  get  {dest.name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)


def download_all() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Models go to {MODELS_DIR}")

    for name, url in URLS.items():
        _fetch(url, MODELS_DIR / name)

    pose = MODELS_DIR / POSE_MODEL
    if pose.exists():
        print(f"  ok   {POSE_MODEL}")
    else:
        from ultralytics.utils.downloads import attempt_download_asset

        print(f"  get  {POSE_MODEL}")
        attempt_download_asset(str(pose))

    from huggingface_hub import hf_hub_download, snapshot_download

    print(f"  hub  {MIVOLO_REPO}")
    hf_hub_download(MIVOLO_REPO, "model.safetensors", local_dir=MODELS_DIR / "mivolo_v2")
    hf_hub_download(MIVOLO_REPO, "config.json", local_dir=MODELS_DIR / "mivolo_v2")

    print(f"  hub  {CLIP_REPO}")
    snapshot_download(
        CLIP_REPO,
        local_dir=MODELS_DIR / CLIP_DIR,
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
    )

    print(f"  hub  {FAIRFACE_REPO}")
    hf_hub_download(FAIRFACE_REPO, FAIRFACE_FILE, local_dir=MODELS_DIR)
    digest = hashlib.sha256((MODELS_DIR / FAIRFACE_FILE).read_bytes()).hexdigest()
    if digest != FAIRFACE_SHA256:
        sys.exit(f"FairFace file has an unexpected SHA-256 ({digest}). Not using it.")

    print("All models present.")


if __name__ == "__main__":
    download_all()
