"""Runs the detectors and attribute models.

The main thread finds and tracks people and faces on every frame (YOLO pose, YuNet).
The attribute models run in a worker thread on the newest frame, so the video stays
smooth while they catch up. Emotion and the face mesh run on every worker step.
Age/gender, ethnicity and BMI change slowly. They run a few times per second per
person, one model per step, always with batch size 1 (new batch sizes make MPS
recompile, which stalls for a moment).

For video files and still images the worker step runs inline after each frame, so the
results do not depend on the speed of the machine."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from .detect import Face, FaceDetector, PoseTracker, match_faces
from .heads import AgeGender, BodyBuild, Emotion, Ethnicity, FaceMesh, mivolo_body_crop
from .paths import MODELS_DIR
from .tracks import Track, TrackStore, is_due
from .util import align_face, crop

ALL_HEADS = ("age_gender", "emotion", "ethnicity", "bmi", "mesh")

# Seconds between two runs of a slow model on the same person.
INTERVALS = {"age_gender": 0.4, "ethnicity": 0.5, "bmi": 1.0}
SLOW_PER_STEP = 2  # people handled by the chosen slow model in one worker step


@dataclass
class Item:
    """One person as seen in a particular frame. Boxes are copied, because the main
    thread moves on to newer frames while the worker is busy."""

    track: Track
    box: np.ndarray
    face: Face | None


@dataclass
class Snapshot:
    frame: np.ndarray
    now: float
    items: list[Item]
    face_boxes: list[np.ndarray]


class Pipeline:
    def __init__(
        self,
        device: str,
        heads: set[str] = set(ALL_HEADS),
        pose_model: str = "yolo11s-pose.pt",
        imgsz: int = 640,
        threaded: bool = True,
    ):
        self.device = device
        self.timing: dict[str, float] = {}
        self.load_seconds: dict[str, float] = {}

        self.pose = self._load("pose", lambda: PoseTracker(MODELS_DIR / pose_model, device, imgsz=imgsz))
        self.faces = self._load("faces", lambda: FaceDetector(MODELS_DIR / "face_detection_yunet_2023mar.onnx"))
        self.models = {}
        if "age_gender" in heads:
            self.models["age_gender"] = self._load("age_gender", lambda: AgeGender(MODELS_DIR / "mivolo_v2", device))
        if "ethnicity" in heads:
            self.models["ethnicity"] = self._load(
                "ethnicity", lambda: Ethnicity(MODELS_DIR / "res34_fair_align_multi_7_20190809.pt", device)
            )
        if "bmi" in heads:
            self.models["bmi"] = self._load("bmi", lambda: BodyBuild(MODELS_DIR / "clip-vit-b32-laion2b", device))
        self.emotion = (
            self._load("emotion", lambda: Emotion(MODELS_DIR / "enet_b0_8_va_mtl.onnx")) if "emotion" in heads else None
        )
        self.mesh = self._load("mesh", lambda: FaceMesh(MODELS_DIR / "face_landmarker.task")) if "mesh" in heads else None

        self.store = TrackStore()
        self.all_faces: list[Face] = []
        self.unmatched_faces: list[Face] = []
        self.warmup()

        self.threaded = threaded
        self._pending: Snapshot | None = None
        self._cond = threading.Condition()
        self._stop = False
        self.worker_rate = 0.0  # worker steps per second
        self._worker = None
        if threaded:
            self._worker = threading.Thread(target=self._worker_loop, name="attributes", daemon=True)
            self._worker.start()

    # ------------------------------------------------------------------ helpers
    def _load(self, name, factory):
        t0 = time.perf_counter()
        obj = factory()
        self.load_seconds[name] = time.perf_counter() - t0
        return obj

    def _record(self, name: str, ms: float) -> None:
        self.timing[name] = ms if name not in self.timing else 0.9 * self.timing[name] + 0.1 * ms

    def _timed(self, name, fn, *args):
        t0 = time.perf_counter()
        out = fn(*args)
        self._record(name, (time.perf_counter() - t0) * 1000)
        return out

    def warmup(self) -> None:
        """Run every model once on dummy input. The first call on MPS compiles kernels and
        can take seconds, which would otherwise freeze the first frames."""
        t0 = time.perf_counter()
        dummy = np.full((720, 1280, 3), 114, np.uint8)
        self.pose.model.predict(dummy, imgsz=self.pose.imgsz, device=self.device, verbose=False)
        patch = np.full((256, 256, 3), 114, np.uint8)
        if "age_gender" in self.models:
            self.models["age_gender"].predict([patch], [patch])
            self.models["age_gender"].predict([None], [patch])
        if "ethnicity" in self.models:
            self.models["ethnicity"].predict([patch])
        if "bmi" in self.models:
            self.models["bmi"].predict([patch])
        if self.emotion is not None:
            self.emotion.predict([patch])
        if self.mesh is not None:
            self.mesh.process(dummy, [np.array([600, 300, 700, 420])])
        self.load_seconds["warmup"] = time.perf_counter() - t0

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        if self._worker is not None:
            self._worker.join(timeout=2)
        if self.mesh is not None:
            self.mesh.landmarker.close()

    # ------------------------------------------------------------------ main thread
    def process(self, frame: np.ndarray, now: float) -> list[Track]:
        t0 = time.perf_counter()
        persons = self._timed("pose", self.pose.update, frame)
        self.all_faces = self._timed("faces", self.faces.detect, frame)
        match_faces(persons, self.all_faces)
        self.unmatched_faces = [f for f in self.all_faces if f.person_id is None]
        tracks = self.store.sync(persons, now)
        self._record("main", (time.perf_counter() - t0) * 1000)

        snapshot = Snapshot(
            frame=frame,
            now=now,
            items=[Item(t, t.box.copy(), t.face) for t in tracks],
            face_boxes=[f.box for f in self.all_faces],
        )
        if self.threaded:
            with self._cond:
                self._pending = snapshot  # older, unprocessed snapshots are dropped
                self._cond.notify()
        else:
            self._attribute_step(snapshot)
        return tracks

    # ------------------------------------------------------------------ worker
    def _worker_loop(self) -> None:
        last = time.perf_counter()
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                snapshot, self._pending = self._pending, None
            if not snapshot.items:  # nobody in view, nothing to count
                last = time.perf_counter()
                continue
            self._attribute_step(snapshot)
            t = time.perf_counter()
            self.worker_rate = 0.9 * self.worker_rate + 0.1 / max(t - last, 1e-6) if self.worker_rate else 1 / (t - last)
            last = t

    def _attribute_step(self, s: Snapshot) -> None:
        if not s.items:
            return
        t0 = time.perf_counter()
        face_crops: dict[int, np.ndarray] = {}
        for it in s.items:
            if it.face is not None:
                c = crop(s.frame, it.face.box, min_size=16)
                if c is not None:
                    face_crops[it.track.track_id] = c

        with_face = [it for it in s.items if it.track.track_id in face_crops]
        if self.emotion is not None and with_face:
            probs, va = self._timed("emotion", self.emotion.predict, [face_crops[it.track.track_id] for it in with_face])
            for it, p, v in zip(with_face, probs, va):
                it.track.add_emotion(p, v)

        if self.mesh is not None and with_face:
            meshes = self._timed("mesh", self.mesh.process, s.frame, [it.face.box for it in with_face])
            for it, m in zip(with_face, meshes):
                if m is not None:
                    it.track.add_mesh(m, s.now)

        self._run_one_slow_head(s, face_crops)
        self._record("worker", (time.perf_counter() - t0) * 1000)

    def _run_one_slow_head(self, s: Snapshot, face_crops: dict) -> None:
        candidates = []
        for head in self.models:
            due = [
                it for it in s.items
                if is_due(it.track, head, s.now, INTERVALS[head]) and (head != "ethnicity" or it.face is not None)
            ]
            if due:
                overdue = max(s.now - it.track.last_run.get(head, -1e9) - INTERVALS[head] for it in due)
                candidates.append((overdue, head, due))
        if not candidates:
            return
        _, head, due = max(candidates, key=lambda c: c[0])
        due = sorted(due, key=lambda it: it.track.last_run.get(head, -1e9))[:SLOW_PER_STEP]
        run = {"age_gender": self._age_gender, "ethnicity": self._ethnicity, "bmi": self._bmi}[head]
        for it in due:
            self._timed(head, run, s, it, face_crops)
            it.track.last_run[head] = s.now

    def _age_gender(self, s: Snapshot, it: Item, face_crops: dict) -> None:
        others = [o.box for o in s.items if o is not it]
        body = mivolo_body_crop(s.frame, it.box, others, s.face_boxes)
        face = face_crops.get(it.track.track_id)
        if face is None and body is None:
            return
        (age, p_female), = self.models["age_gender"].predict([face], [body])
        it.track.add_age_gender(age, p_female)

    def _ethnicity(self, s: Snapshot, it: Item, face_crops: dict) -> None:
        chip = align_face(s.frame, it.face.landmarks)
        if chip is not None:
            it.track.add_race(self.models["ethnicity"].predict([chip])[0])

    def _bmi(self, s: Snapshot, it: Item, face_crops: dict) -> None:
        body = crop(s.frame, it.box, min_size=32)
        if body is not None:
            probs, bmi = self.models["bmi"].predict([body])
            it.track.add_build(probs[0], float(bmi[0]))
