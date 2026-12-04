"""Export the InferEverything models for the browser version in web/app.

Run with the project's own environment, after `uv run python -m infer_everything.download`:

    .venv/bin/python web/export.py

Writes web/dist/models/ (not committed) and web/dist/models/manifest.json with the size and
SHA-256 of every file. Each export is checked against the PyTorch model it came from.

| File | Source | Licence |
|---|---|---|
| yolo11s-pose.fp16.onnx | Ultralytics YOLO11s-pose, dynamic height and width | AGPL-3.0 |
| yunet.onnx | OpenCV Zoo YuNet 2023mar, input made dynamic | MIT |
| face_landmarker.task | MediaPipe Face Landmarker, copied | Apache-2.0 |
| emotion.onnx | HSEmotion enet_b0_8_va_mtl, copied | Apache-2.0 |
| mivolo_v2.fp16.onnx | MiVOLO v2 (face and body, 6 x 384 x 384) | CC BY-NC 4.0 |
| clip_vision.fp16.onnx | CLIP ViT-B/32 LAION-2B image tower, normalized embedding | MIT |
| bmi_text.json | CLIP text embeddings of the four build classes and the logit scale | MIT |

The large models are stored as float16 for WebGPU. Inputs and outputs stay float32.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")  # never let Ultralytics pip-install anything

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = ROOT / "models"
OUT = ROOT / "web" / "dist" / "models"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def to_fp16(src: Path, dst: Path) -> None:
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = onnx.load(str(src))
    half = convert_float_to_float16(model, keep_io_types=True)
    onnx.save(half, str(dst))


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def report(name: str, a: np.ndarray, b: np.ndarray) -> float:
    diff = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())
    print(f"  {name}: max |diff| {diff:.2e}")
    return diff


# --------------------------------------------------------------------------- pose
def export_pose() -> None:
    from ultralytics import YOLO

    print("YOLO11s-pose")
    model = YOLO(str(MODELS / "yolo11s-pose.pt"), task="pose")
    exported = Path(model.export(format="onnx", imgsz=640, dynamic=True, simplify=False, opset=17, half=False,
                                 device="cpu", verbose=False))
    fp32 = OUT / "yolo11s-pose.fp32.onnx"
    shutil.move(exported, fp32)
    to_fp16(fp32, OUT / "yolo11s-pose.fp16.onnx")

    # The raw head output of PyTorch and both ONNX files on the same 640 x 384 input.
    x = torch.rand(1, 3, 384, 640)
    net = model.model.float().eval()
    with torch.inference_mode():
        ref = net(x)
    ref = (ref[0] if isinstance(ref, (list, tuple)) else ref).numpy()
    out32 = session(fp32).run(None, {"images": x.numpy()})[0]
    out16 = session(OUT / "yolo11s-pose.fp16.onnx").run(None, {"images": x.numpy()})[0]
    print(f"  output {out32.shape}")
    report("fp32 vs PyTorch", out32, ref)
    report("fp16 vs PyTorch (box coordinates in pixels)", out16, ref)
    fp32.unlink()


# --------------------------------------------------------------------------- faces
def export_yunet() -> None:
    """YuNet's ONNX declares a fixed 640 x 640 input. OpenCV ignores that and feeds the frame
    size padded to a multiple of 32. ONNX Runtime enforces it, so the height and width are
    made symbolic. The network itself is fully convolutional."""
    print("YuNet")
    model = onnx.load(str(MODELS / "face_detection_yunet_2023mar.onnx"))
    dims = model.graph.input[0].type.tensor_type.shape.dim
    dims[2].ClearField("dim_value"); dims[2].dim_param = "height"
    dims[3].ClearField("dim_value"); dims[3].dim_param = "width"
    for output in model.graph.output:
        output.type.tensor_type.ClearField("shape")  # the anchor count follows the input size
    del model.graph.value_info[:]
    dst = OUT / "yunet.onnx"
    onnx.save(model, str(dst))
    x = np.random.rand(1, 3, 288, 480).astype(np.float32)
    outs = session(dst).run(None, {"input": x})
    print("  480 x 288 input gives", [o.shape for o in outs[:3]])


def copy_plain() -> None:
    shutil.copy(MODELS / "face_landmarker.task", OUT / "face_landmarker.task")
    shutil.copy(MODELS / "enet_b0_8_va_mtl.onnx", OUT / "emotion.onnx")
    print("face_landmarker.task and emotion.onnx copied")


# --------------------------------------------------------------------------- age, gender
def fold_as_conv_transpose(x, output_size, kernel_size, dilation=1, padding=0, stride=1):
    """F.fold for square kernels without dilation, as conv_transpose2d. Unfold puts the channel
    outermost (index c * k * k + ki * k + kj), so each channel is one group whose k * k inputs
    each place their value at one kernel offset."""
    assert dilation == 1 and isinstance(kernel_size, int) and isinstance(padding, int) and isinstance(stride, int)
    import torch.nn.functional as F

    k = kernel_size
    batch, ckk, _ = x.shape
    channels = ckk // (k * k)
    out_h, out_w = output_size
    h = (out_h + 2 * padding - k) // stride + 1
    w = (out_w + 2 * padding - k) // stride + 1
    # Built in NumPy so the exporter sees a constant, not indexing operations.
    one_hot = np.zeros((ckk, 1, k, k), np.float32)
    pos = np.arange(ckk) % (k * k)
    one_hot[np.arange(ckk), 0, pos // k, pos % k] = 1.0
    weight = torch.from_numpy(one_hot).to(x.dtype)
    extra_h = out_h - ((h - 1) * stride - 2 * padding + k)
    extra_w = out_w - ((w - 1) * stride - 2 * padding + k)
    return F.conv_transpose2d(x.reshape(batch, ckk, h, w), weight, stride=stride, padding=padding,
                              output_padding=(extra_h, extra_w), groups=channels)


def export_mivolo() -> None:
    from infer_everything.heads import AgeGender

    print("MiVOLO v2")
    head = AgeGender(MODELS / "mivolo_v2", "cpu")  # float32 on the CPU
    net = head.model.float().eval()
    x = torch.randn(1, 6, head.input_size, head.input_size)
    with torch.inference_mode():
        ref = net(x).numpy()
    fp32 = OUT / "mivolo_v2.fp32.onnx"
    # VOLO's outlook attention ends in F.fold (col2im). ONNX has Col2Im only from opset 18 and
    # ONNX Runtime's WebGPU backend does not run it, so the export uses the same sum written as
    # a grouped transposed convolution with one-hot weights. It is checked against the original.
    import torch.nn.functional as F

    original_fold = F.fold
    F.fold = fold_as_conv_transpose
    try:
        with torch.inference_mode():
            report("fold as transposed convolution vs F.fold", net(x).numpy(), ref)
        torch.onnx.export(net, (x,), str(fp32), input_names=["input"], output_names=["output"],
                          opset_version=17, dynamo=False)
    finally:
        F.fold = original_fold
    to_fp16(fp32, OUT / "mivolo_v2.fp16.onnx")
    report("fp32 vs PyTorch", session(fp32).run(None, {"input": x.numpy()})[0], ref)
    out16 = session(OUT / "mivolo_v2.fp16.onnx").run(None, {"input": x.numpy()})[0]
    report("fp16 vs PyTorch (raw outputs)", out16, ref)
    age = lambda o: o[:, 2] * (head.max_age - head.min_age) + head.avg_age  # noqa: E731
    report("fp16 vs PyTorch, age in years", age(out16), age(ref))
    fp32.unlink()
    meta = {"input_size": head.input_size, "min_age": head.min_age, "max_age": head.max_age, "avg_age": head.avg_age}
    (OUT / "mivolo_v2.json").write_text(json.dumps(meta))


# --------------------------------------------------------------------------- BMI
def export_clip() -> None:
    import torch.nn.functional as F

    from infer_everything.heads import BUILD_CLASSES, BodyBuild, _pooled

    print("CLIP ViT-B/32 image tower")
    head = BodyBuild(MODELS / "clip-vit-b32-laion2b", "cpu")

    class Vision(torch.nn.Module):
        def __init__(self, clip):
            super().__init__()
            self.clip = clip

        def forward(self, pixel_values):
            return F.normalize(_pooled(self.clip.get_image_features(pixel_values=pixel_values)), dim=-1)

    net = Vision(head.model.float().eval()).eval()
    x = torch.randn(1, 3, 224, 224)
    fp32 = OUT / "clip_vision.fp32.onnx"
    torch.onnx.export(net, (x,), str(fp32), input_names=["pixel_values"], output_names=["embedding"],
                      opset_version=17, dynamo=False)
    to_fp16(fp32, OUT / "clip_vision.fp16.onnx")
    with torch.inference_mode():
        ref = net(x).numpy()
    report("fp32 vs PyTorch", session(fp32).run(None, {"pixel_values": x.numpy()})[0], ref)
    out16 = session(OUT / "clip_vision.fp16.onnx").run(None, {"pixel_values": x.numpy()})[0]
    report("fp16 vs PyTorch (unit embedding)", out16, ref)
    text = head.text.float().numpy()
    probs = lambda e: torch.tensor(head.scale * e @ text.T).softmax(-1).numpy()  # noqa: E731
    report("fp16 vs PyTorch, class probabilities", probs(out16), probs(ref))
    fp32.unlink()
    processor = head.processor.image_processor
    (OUT / "bmi_text.json").write_text(json.dumps({
        "classes": [c.name for c in BUILD_CLASSES],
        "bmi": [c.bmi for c in BUILD_CLASSES],
        "embeddings": np.round(text, 7).tolist(),
        "scale": head.scale,
        "image_mean": list(processor.image_mean),
        "image_std": list(processor.image_std),
        "size": 224,
    }))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    steps = {"pose": export_pose, "yunet": export_yunet, "copy": copy_plain, "mivolo": export_mivolo,
             "clip": export_clip}
    for name, step in steps.items():
        if not only or name in only:
            step()
    manifest = {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for name, info in manifest.items():
        print(f"{name:28s} {info['bytes'] / 1e6:8.1f} MB  {info['sha256'][:12]}")


if __name__ == "__main__":
    main()
