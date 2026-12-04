"""Upload web/dist/models/ to the public Hugging Face model repository the page loads from.

    .venv/bin/python web/push_models.py

Uses the Hugging Face token already stored on this machine. Prints the commit to pin in the
page (publish_site.py --revision).
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi

REPO = "alfstg/infereverything-web"
DIST = Path(__file__).resolve().parent / "dist" / "models"

CARD = """---
license: other
license_name: mixed
tags:
- onnx
- webgpu
- pose-estimation
- face-detection
- age-estimation
- emotion-recognition
---

# InferEverything web models

Model files for the browser version of [InferEverything](https://github.com/alfonsostg/InferEverything),
served to <https://alfonsosantiago.me/InferEverything/>. The page checks every file against the
SHA-256 in `manifest.json` before it uses it. Nothing is uploaded from the page.

| File | Source | Licence |
|---|---|---|
| `yolo11s-pose.fp16.onnx` | Ultralytics YOLO11s-pose, exported with free height and width, float16 | AGPL-3.0 |
| `yunet.onnx` | OpenCV Zoo YuNet 2023mar, input made dynamic | MIT |
| `face_landmarker.task` | Google MediaPipe Face Landmarker, unchanged | Apache-2.0 |
| `emotion.onnx` | HSEmotion `enet_b0_8_va_mtl` (A. Savchenko), unchanged | Apache-2.0 |
| `mivolo_v2.fp16.onnx`, `mivolo_v2.json` | MiVOLO v2 (`iitolstykh/mivolo_v2`), face and body input, float16 | CC BY-NC 4.0 |
| `clip_vision.fp16.onnx`, `bmi_text.json` | CLIP ViT-B/32 LAION-2B (OpenCLIP) image tower and the text embeddings of four build classes | MIT |

MiVOLO's outlook attention uses `F.fold`. The export replaces it with the same sum written as a
grouped transposed convolution, which ONNX Runtime's WebGPU backend can run. It gives identical
outputs. The MiVOLO weights are licensed for non-commercial use only.

Every export is checked against the PyTorch model it came from (`web/export.py` in the
repository), and the browser outputs against the Python app (`web/app/parity.html`).
"""


def main() -> None:
    api = HfApi()
    api.create_repo(REPO, repo_type="model", exist_ok=True, private=False)
    (DIST / "README.md").write_text(CARD)
    info = api.upload_folder(folder_path=str(DIST), repo_id=REPO, repo_type="model",
                             commit_message="Model files for the InferEverything browser version")
    print(f"https://huggingface.co/{REPO}")
    print(f"revision {info.oid}")


if __name__ == "__main__":
    main()
