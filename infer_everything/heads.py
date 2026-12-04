"""Pretrained attribute models. Each class takes image crops and returns raw estimates.
Smoothing over time happens in tracks.py."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .util import IMAGENET_MEAN, IMAGENET_STD, pad_to_square, softmax, to_imagenet_tensor


# --------------------------------------------------------------------------- age, gender
class AgeGender:
    """MiVOLO v2 (Kuprashevich & Tolstykh). Uses a face crop and a body crop together.
    Either crop may be missing. Weights: iitolstykh/mivolo_v2, CC BY-NC 4.0."""

    def __init__(self, weights_dir: Path, device: str):
        import torch
        from mivolo.model.create_timm_model import create_model
        from safetensors.torch import load_file

        cfg = json.loads((weights_dir / "config.json").read_text())
        self.input_size = cfg["input_size"]
        self.min_age, self.max_age, self.avg_age = cfg["min_age"], cfg["max_age"], cfg["avg_age"]
        model = create_model(
            cfg["model_name"], num_classes=cfg["num_classes"], in_chans=cfg["in_chans"], pretrained=False
        )
        state = load_file(str(weights_dir / "model.safetensors"))
        model.load_state_dict({k.removeprefix("mivolo.model."): v for k, v in state.items()})
        self.device = device
        self.dtype = torch.float16 if device in ("mps", "cuda") else torch.float32
        self.model = model.to(device=device, dtype=self.dtype).eval()

    def predict(self, faces: list[np.ndarray | None], bodies: list[np.ndarray | None]) -> list[tuple[float, float]]:
        """Returns (age in years, probability of 'female') per person."""
        import torch
        from mivolo.data.misc import prepare_classification_images

        mean, std = IMAGENET_MEAN.tolist(), IMAGENET_STD.tolist()
        with torch.inference_mode():
            f = prepare_classification_images(faces, self.input_size, mean, std)
            b = prepare_classification_images(bodies, self.input_size, mean, std)
            x = torch.cat([f, b], dim=1).to(device=self.device, dtype=self.dtype)
            out = self.model(x).float().cpu()
        p_female = out[:, :2].softmax(-1)[:, 1]
        age = out[:, 2] * (self.max_age - self.min_age) + self.avg_age
        return list(zip(age.tolist(), p_female.tolist()))


def mivolo_body_crop(frame: np.ndarray, person_box, other_person_boxes, face_boxes) -> np.ndarray | None:
    """Body crop as MiVOLO was trained on it. Every face (the person's own included) and
    any overlapping other person is blacked out. Port of mivolo.structures.crop_object."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in np.clip(np.round(person_box), 0, [w, h, w, h]))
    img = frame[y1:y2, x1:x2].copy()
    ch, cw = img.shape[:2]
    if ch < 50 or cw < 50:
        return None
    round_rate = 0.3
    for kind, boxes in (("person", other_person_boxes), ("face", face_boxes)):
        for ob in boxes:
            ox1, oy1 = max(int(ob[0]) - x1, 0), max(int(ob[1]) - y1, 0)
            ox2, oy2 = min(int(ob[2]) - x1, cw), min(int(ob[3]) - y1, ch)
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            if kind == "person":
                oy1 = 0 if oy1 / ch < round_rate else oy1
                oy2 = ch if (ch - oy2) / ch < round_rate else oy2
                ox1 = 0 if ox1 / cw < round_rate else ox1
                ox2 = cw if (cw - ox2) / cw < round_rate else ox2
            img[oy1:oy2, ox1:ox2] = 0
    if np.count_nonzero(img) / img.size < 0.4:
        return None
    return img


# --------------------------------------------------------------------------- emotion
EMOTIONS = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"]


class Emotion:
    """HSEmotion enet_b0_8_va_mtl (Savchenko), trained on AffectNet. Eight expressions
    plus valence and arousal. Apache-2.0."""

    def __init__(self, model_path: Path, threads: int = 6):
        import onnxruntime as ort

        # The default thread count also uses the efficiency cores and is about twice as
        # slow on Apple silicon as 6 threads (5.6 ms against 11.6 ms per face on an M5 Pro).
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, faces: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Returns probabilities (n, 8) and valence/arousal (n, 2)."""
        x = np.stack([to_imagenet_tensor(f, 224) for f in faces])
        out = self.session.run(None, {self.input_name: x})[0]
        return softmax(out[:, :8]), out[:, 8:10]


# --------------------------------------------------------------------------- ethnicity
RACES = ["White", "Black", "Latino/Hispanic", "East Asian", "Southeast Asian", "Indian", "Middle Eastern"]


class Ethnicity:
    """FairFace ResNet-34 (Kärkkäinen & Joo), 7-group model. Outputs 18 logits:
    7 race groups, 2 genders and 9 age bins. Only the race groups are used here."""

    def __init__(self, weights: Path, device: str):
        import torch
        import torchvision

        model = torchvision.models.resnet34()
        model.fc = torch.nn.Linear(512, 18)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.device = device
        self.model = model.to(device).eval()

    def predict(self, chips: list[np.ndarray]) -> np.ndarray:
        """chips: aligned face chips (see util.align_face). Returns probabilities (n, 7)."""
        import torch

        x = torch.from_numpy(np.stack([to_imagenet_tensor(c, 224) for c in chips])).to(self.device)
        with torch.inference_mode():
            logits = self.model(x)[:, :7].float().cpu().numpy()
        return softmax(logits)


# --------------------------------------------------------------------------- body build / BMI
@dataclass(frozen=True)
class BuildClass:
    name: str
    bmi: float  # representative BMI of the class
    prompts: tuple[str, ...]


BUILD_CLASSES = (
    BuildClass("underweight", 17.5, (
        "a photo of a very thin person",
        "a photo of an underweight person",
        "a photo of a skinny, bony person",
    )),
    BuildClass("normal", 22.0, (
        "a photo of a person with a normal, healthy weight",
        "a photo of a person of average build",
        "a photo of a fit, slim person",
    )),
    BuildClass("overweight", 27.5, (
        "a photo of a slightly overweight person",
        "a photo of a chubby person",
        "a photo of a person carrying some extra weight",
    )),
    BuildClass("obese", 34.0, (
        "a photo of an obese person",
        "a photo of a very overweight person",
        "a photo of a heavyset, obese person",
    )),
)


class BodyBuild:
    """Zero-shot body-build classifier with CLIP ViT-B/32 (LAION-2B, MIT licence).

    No openly licensed BMI model with downloadable weights exists (December 2026). This
    head compares the body crop with text prompts for four weight classes and reports
    the probability-weighted class BMI. It is uncalibrated and meant as a placeholder."""

    def __init__(self, model_dir: Path, device: str):
        import torch
        import torch.nn.functional as F
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.model = CLIPModel.from_pretrained(str(model_dir)).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(str(model_dir))
        class_embeddings = []
        with torch.inference_mode():
            for cls in BUILD_CLASSES:
                tok = self.processor(text=list(cls.prompts), return_tensors="pt", padding=True).to(device)
                emb = F.normalize(_pooled(self.model.get_text_features(**tok)), dim=-1).mean(0)
                class_embeddings.append(F.normalize(emb, dim=-1))
        self.text = torch.stack(class_embeddings)
        self.scale = float(self.model.logit_scale.detach().exp())
        self.class_bmi = np.array([c.bmi for c in BUILD_CLASSES], np.float32)

    def predict(self, bodies: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Returns class probabilities (n, 4) and expected BMI (n,)."""
        import torch
        import torch.nn.functional as F

        # Pad to a square first so CLIP's centre crop keeps the head and the feet.
        images = [cv2.cvtColor(pad_to_square(b), cv2.COLOR_BGR2RGB) for b in bodies]
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)
        with torch.inference_mode():
            emb = F.normalize(_pooled(self.model.get_image_features(pixel_values=pixels)), dim=-1)
            probs = (self.scale * emb @ self.text.T).softmax(-1).float().cpu().numpy()
        return probs, probs @ self.class_bmi


def _pooled(features):
    """transformers 5 returns an output object from get_*_features. Older versions return a tensor."""
    return features if hasattr(features, "dim") else features.pooler_output


# --------------------------------------------------------------------------- face mesh
@dataclass
class MeshFace:
    box: np.ndarray
    points: np.ndarray  # (478, 2) pixel coordinates
    eye_closure: float  # 0 open .. 1 closed (mean of both eyeBlink blendshapes)
    jaw_open: float
    yaw: float  # degrees
    pitch: float
    roll: float


class FaceMesh:
    """MediaPipe Face Landmarker: 478 landmarks, 52 blendshapes and the head pose matrix.
    Apache-2.0.

    MediaPipe's own face detector is short-range and misses faces that fill less than
    about a fifth of the frame. The landmarker therefore runs on a square crop around
    each face that YuNet found."""

    CONTEXT = 1.0  # the crop side is (1 + CONTEXT) times the face size

    def __init__(self, model_path: Path):
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        options = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def process(self, frame: np.ndarray, face_boxes: list) -> list[MeshFace | None]:
        import mediapipe as mp

        H, W = frame.shape[:2]
        out = []
        for x1, y1, x2, y2 in face_boxes:
            side = max(x2 - x1, y2 - y1) * (1 + self.CONTEXT)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            ox, oy = int(round(cx - side / 2)), int(round(cy - side / 2))
            s = int(round(side))
            # Pad instead of clipping, so the face stays centred near image borders.
            patch = np.zeros((s, s, 3), np.uint8)
            sx1, sy1, sx2, sy2 = max(ox, 0), max(oy, 0), min(ox + s, W), min(oy + s, H)
            if sx2 <= sx1 or sy2 <= sy1:
                out.append(None)
                continue
            patch[sy1 - oy : sy2 - oy, sx1 - ox : sx2 - ox] = frame[sy1:sy2, sx1:sx2]
            if s < 192:
                scale = 192 / s
                patch = cv2.resize(patch, (192, 192))
            else:
                scale = 1.0
            rgb = np.ascontiguousarray(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))
            result = self.landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.face_landmarks:
                out.append(None)
                continue
            ph, pw = rgb.shape[:2]
            pts = np.array([[p.x * pw / scale + ox, p.y * ph / scale + oy] for p in result.face_landmarks[0]],
                           np.float32)
            shapes = {c.category_name: c.score for c in result.face_blendshapes[0]} if result.face_blendshapes else {}
            pitch = yaw = roll = 0.0
            if result.facial_transformation_matrixes:
                pitch, yaw, roll = _euler_degrees(np.asarray(result.facial_transformation_matrixes[0]))
            out.append(MeshFace(
                box=np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()]),
                points=pts,
                eye_closure=(shapes.get("eyeBlinkLeft", 0.0) + shapes.get("eyeBlinkRight", 0.0)) / 2,
                jaw_open=shapes.get("jawOpen", 0.0),
                yaw=yaw, pitch=pitch, roll=roll,
            ))
        return out


def _euler_degrees(matrix: np.ndarray) -> tuple[float, float, float]:
    """Rotation angles about x (pitch), y (yaw) and z (roll) of MediaPipe's face transform."""
    angles, *_ = cv2.RQDecomp3x3(matrix[:3, :3].astype(np.float64))
    return float(angles[0]), float(angles[1]), float(angles[2])
