"""Fixtures for web/test_core.mjs: the exact model inputs the Python app builds, so the
browser's image preparation can be compared number by number.

    .venv/bin/python web/make_fixtures.py      (after web/make_reference.py)

Writes web/parity/fixtures/: raw RGBA images (*.rgba with a JSON header) and float32 tensors
(*.f32), plus fixtures.json describing them.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PARITY = ROOT / "web" / "parity"
OUT = PARITY / "fixtures"


def save_image(name: str, bgr: np.ndarray, index: dict) -> None:
    rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    (OUT / f"{name}.rgba").write_bytes(rgba.tobytes())
    index[name] = {"kind": "image", "width": bgr.shape[1], "height": bgr.shape[0]}


def save_tensor(name: str, arr: np.ndarray, index: dict, **meta) -> None:
    arr = np.ascontiguousarray(arr, np.float32)
    (OUT / f"{name}.f32").write_bytes(arr.tobytes())
    index[name] = {"kind": "tensor", "shape": list(arr.shape), **meta}


def main() -> None:
    import torch
    from mivolo.data.misc import prepare_classification_images
    from transformers import CLIPProcessor
    from ultralytics.data.augment import LetterBox

    from infer_everything.util import IMAGENET_MEAN, IMAGENET_STD, pad_to_square, to_imagenet_tensor

    OUT.mkdir(parents=True, exist_ok=True)
    index: dict = {}
    frame = cv2.imread(str(PARITY / "zidane" / "frame.png"))
    save_image("frame", frame, index)

    # YOLO letterbox as the predictor builds it (auto=True, stride 32), RGB / 255, CHW.
    lb = LetterBox((640, 640), auto=True, stride=32)(image=frame)
    save_tensor("yolo_input", lb[..., ::-1].transpose(2, 0, 1) / 255.0, index)

    # YuNet blob: shrink to a longest side of 480, pad to a multiple of 32, BGR 0-255.
    scale = min(1.0, 480 / max(frame.shape[:2]))
    small = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)))
    pad_w = (small.shape[1] - 1) // 32 * 32 + 32
    pad_h = (small.shape[0] - 1) // 32 * 32 + 32
    padded = cv2.copyMakeBorder(small, 0, pad_h - small.shape[0], 0, pad_w - small.shape[1], cv2.BORDER_CONSTANT, value=0)
    save_tensor("yunet_input", padded.transpose(2, 0, 1).astype(np.float32), index)

    face = cv2.imread(str(PARITY / "zidane" / "p0_face.png"))
    body = cv2.imread(str(PARITY / "zidane" / "p0_body.png"))
    bmi = cv2.imread(str(PARITY / "zidane" / "p0_bmi.png"))
    save_image("face", face, index)
    save_image("body", body, index)
    save_image("bmi", bmi, index)
    save_tensor("emotion_input", to_imagenet_tensor(face, 224), index)
    mean, std = IMAGENET_MEAN.tolist(), IMAGENET_STD.tolist()
    mivolo = torch.cat([prepare_classification_images([face], 384, mean, std),
                        prepare_classification_images([body], 384, mean, std)], dim=1)
    save_tensor("mivolo_input", mivolo[0].numpy(), index)
    mivolo_noface = torch.cat([prepare_classification_images([None], 384, mean, std),
                               prepare_classification_images([body], 384, mean, std)], dim=1)
    save_tensor("mivolo_input_noface", mivolo_noface[0].numpy(), index)
    processor = CLIPProcessor.from_pretrained(str(ROOT / "models" / "clip-vit-b32-laion2b"))
    pixels = processor(images=[cv2.cvtColor(pad_to_square(bmi), cv2.COLOR_BGR2RGB)], return_tensors="pt")["pixel_values"]
    save_tensor("clip_input", pixels[0].numpy(), index)

    # Euler angles of random rotations (and a few with flips) as heads._euler_degrees gets them.
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(40):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        m = np.eye(4)
        m[:3, :3] = q * rng.uniform(0.5, 2.0)  # MediaPipe's matrix carries a scale
        angles, *_ = cv2.RQDecomp3x3(m[:3, :3])
        cases.append({"matrix_row_major": m.ravel().tolist(), "angles": [float(a) for a in angles]})
    index["euler"] = {"kind": "json", "cases": cases}
    (OUT / "fixtures.json").write_text(json.dumps(index))
    print(f"wrote {len(index)} fixtures to {OUT}")


if __name__ == "__main__":
    main()
