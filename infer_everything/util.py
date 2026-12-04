from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def pick_device(preference: str = "auto") -> str:
    import torch

    if preference != "auto":
        return preference
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def clip_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        max(0, int(round(x1))),
        max(0, int(round(y1))),
        min(width, int(round(x2))),
        min(height, int(round(y2))),
    )


def crop(img: np.ndarray, box, min_size: int = 8) -> np.ndarray | None:
    x1, y1, x2, y2 = clip_box(box, img.shape[1], img.shape[0])
    if x2 - x1 < min_size or y2 - y1 < min_size:
        return None
    return img[y1:y2, x1:x2].copy()


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def pad_to_square(img: np.ndarray, value: int = 114) -> np.ndarray:
    h, w = img.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return cv2.copyMakeBorder(
        img, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=(value,) * 3
    )


def to_imagenet_tensor(bgr: np.ndarray, size: int) -> np.ndarray:
    """Resize, convert BGR to RGB and normalize with ImageNet statistics. Returns CHW float32."""
    rgb = cv2.cvtColor(cv2.resize(bgr, (size, size)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# Five reference points of a FairFace training chip. FairFace used dlib.get_face_chip
# with padding 0.25. These are dlib's mean-face positions for the eye centres, the nose
# tip and the mouth corners, mapped into a chip with that padding (x+0.25)/1.5.
FAIRFACE_CHIP_POINTS = np.array(
    [
        [0.317, 0.311],  # eye on the left side of the image
        [0.670, 0.311],  # eye on the right side of the image
        [0.493, 0.510],  # nose tip
        [0.336, 0.687],  # mouth corner, left side of the image
        [0.651, 0.687],  # mouth corner, right side of the image
    ],
    np.float32,
)


def align_face(img: np.ndarray, points5: np.ndarray, size: int = 224) -> np.ndarray | None:
    """Warp a face to a FairFace-style chip using its five landmarks."""
    src = np.asarray(points5, np.float32).copy()
    if src[0, 0] > src[1, 0]:
        src[[0, 1]] = src[[1, 0]]
    if src[3, 0] > src[4, 0]:
        src[[3, 4]] = src[[4, 3]]
    matrix, _ = cv2.estimateAffinePartial2D(src, FAIRFACE_CHIP_POINTS * size, method=cv2.LMEDS)
    if matrix is None:
        return None
    return cv2.warpAffine(img, matrix, (size, size), borderMode=cv2.BORDER_REPLICATE)
