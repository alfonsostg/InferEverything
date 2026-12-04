"""People (with pose and track IDs) and faces, and the matching between them."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

# COCO keypoint indices used to locate the head.
NOSE, LEFT_EYE, RIGHT_EYE = 0, 1, 2


@dataclass
class Face:
    box: np.ndarray  # x1, y1, x2, y2
    landmarks: np.ndarray  # (5, 2): two eyes, nose tip, two mouth corners
    score: float
    person_id: int | None = None


@dataclass
class Person:
    track_id: int
    box: np.ndarray  # x1, y1, x2, y2
    conf: float
    keypoints: np.ndarray  # (17, 3): x, y, confidence
    face: Face | None = field(default=None)


class PoseTracker:
    """YOLO pose model with ByteTrack. One pass gives boxes, 17 keypoints and track IDs."""

    def __init__(self, weights: Path, device: str, conf: float = 0.35, imgsz: int = 640):
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="pose")
        self.device = device
        self.conf = conf
        self.imgsz = imgsz

    def update(self, frame: np.ndarray) -> list[Person]:
        result = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        if result.keypoints is not None:
            kpts = result.keypoints.data.cpu().numpy()
        else:
            kpts = np.zeros((len(ids), 17, 3), np.float32)
        return [Person(int(tid), xyxy[k], float(confs[k]), kpts[k]) for k, tid in enumerate(ids)]


class FaceDetector:
    """OpenCV YuNet face detector. It runs on a downscaled copy of the frame for speed."""

    def __init__(self, model_path: Path, score: float = 0.7, max_side: int = 480):
        self.detector = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score, 0.3, 5000)
        self.max_side = max_side

    def detect(self, frame: np.ndarray) -> list[Face]:
        h, w = frame.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        img = cv2.resize(frame, (round(w * scale), round(h * scale))) if scale < 1 else frame
        self.detector.setInputSize((img.shape[1], img.shape[0]))
        _, rows = self.detector.detect(img)
        if rows is None:
            return []
        faces = []
        for row in rows:
            x, y, bw, bh = row[:4] / scale
            landmarks = row[4:14].reshape(5, 2) / scale
            faces.append(Face(np.array([x, y, x + bw, y + bh], np.float32), landmarks, float(row[14])))
        return faces


def _head_point(person: Person, kp_conf: float = 0.3) -> np.ndarray:
    head = person.keypoints[[NOSE, LEFT_EYE, RIGHT_EYE]]
    visible = head[:, 2] > kp_conf
    if visible.any():
        return head[visible, :2].mean(axis=0)
    x1, y1, x2, y2 = person.box
    return np.array([(x1 + x2) / 2, y1 + 0.12 * (y2 - y1)])


def match_faces(persons: list[Person], faces: list[Face], max_dist: float = 1.5) -> None:
    """Give each person at most one face. The face centre must lie inside the person box,
    close to the head keypoints. Distances are measured in face sizes."""
    if not persons or not faces:
        return
    cost = np.full((len(persons), len(faces)), 1e6)
    for i, person in enumerate(persons):
        head = _head_point(person)
        x1, y1, x2, y2 = person.box
        for j, face in enumerate(faces):
            fx1, fy1, fx2, fy2 = face.box
            centre = np.array([(fx1 + fx2) / 2, (fy1 + fy2) / 2])
            size = max(fx2 - fx1, fy2 - fy1, 1.0)
            margin = 0.1 * size
            if not (x1 - margin <= centre[0] <= x2 + margin and y1 - margin <= centre[1] <= y2 + margin):
                continue
            dist = np.linalg.norm(centre - head) / size
            if dist < max_dist:
                cost[i, j] = dist
    for i, j in zip(*linear_sum_assignment(cost)):
        if cost[i, j] < 1e5:
            persons[i].face = faces[j]
            faces[j].person_id = persons[i].track_id
