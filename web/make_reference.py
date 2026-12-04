"""Reference outputs of the Python app for the browser parity checks.

    .venv/bin/python web/make_reference.py [image ...]

Default images are Ultralytics' two sample photos (zidane.jpg, bus.jpg). For each image this
writes web/parity/<name>/ with the frame, every crop a model sees (PNG, so the browser decodes
the same pixels), and reference.json with:

- the YOLO pose detections (conf 0.35, IoU 0.7, imgsz 640) and YuNet faces,
- the face each person gets from match_faces,
- per person: emotion probabilities and valence/arousal, MiVOLO age and P(female) on the
  face and body crops, CLIP build probabilities and BMI, and the face mesh yaw, pitch and
  eye closure. All on the CPU in float32.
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

from infer_everything.detect import FaceDetector, Person, match_faces  # noqa: E402
from infer_everything.heads import AgeGender, BodyBuild, Emotion, FaceMesh, mivolo_body_crop  # noqa: E402
from infer_everything.util import crop  # noqa: E402

MODELS = ROOT / "models"
OUT = ROOT / "web" / "parity"


def r(x, nd=5):
    return None if x is None else [round(float(v), nd) for v in np.ravel(x)]


def main(paths: list[Path]) -> None:
    from ultralytics import YOLO

    yolo = YOLO(str(MODELS / "yolo11s-pose.pt"), task="pose")
    faces_det = FaceDetector(MODELS / "face_detection_yunet_2023mar.onnx")
    emotion = Emotion(MODELS / "enet_b0_8_va_mtl.onnx")
    age_gender = AgeGender(MODELS / "mivolo_v2", "cpu")
    build = BodyBuild(MODELS / "clip-vit-b32-laion2b", "cpu")
    mesh = FaceMesh(MODELS / "face_landmarker.task")

    for path in paths:
        name = path.stem
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        frame = cv2.imread(str(path))
        cv2.imwrite(str(out / "frame.png"), frame)
        res = yolo.predict(frame, conf=0.35, iou=0.7, imgsz=640, device="cpu", verbose=False)[0]
        boxes = res.boxes.xyxy.numpy()
        confs = res.boxes.conf.numpy()
        kpts = res.keypoints.data.numpy() if res.keypoints is not None else np.zeros((len(boxes), 17, 3))
        persons = [Person(k, boxes[k], float(confs[k]), kpts[k]) for k in range(len(boxes))]
        faces = faces_det.detect(frame)
        match_faces(persons, faces)
        face_boxes = [f.box for f in faces]

        people = []
        for k, p in enumerate(persons):
            item = {"index": k, "box": r(p.box, 2), "conf": round(p.conf, 4), "keypoints": r(p.keypoints, 2),
                    "face": None}
            face_crop = None
            if p.face is not None:
                item["face"] = {"box": r(p.face.box, 2), "score": round(p.face.score, 4),
                                "landmarks": r(p.face.landmarks, 2)}
                face_crop = crop(frame, p.face.box, min_size=16)
            others = [o.box for o in persons if o is not p]
            body = mivolo_body_crop(frame, p.box, others, face_boxes)
            bmi_crop = crop(frame, p.box, min_size=32)
            if face_crop is not None:
                cv2.imwrite(str(out / f"p{k}_face.png"), face_crop)
                probs, va = emotion.predict([face_crop])
                item["emotion"] = {"probs": r(probs[0]), "va": r(va[0])}
                m = mesh.process(frame, [p.face.box])[0]
                if m is not None:
                    item["mesh"] = {"yaw": round(m.yaw, 3), "pitch": round(m.pitch, 3),
                                    "eye_closure": round(m.eye_closure, 4)}
            if body is not None:
                cv2.imwrite(str(out / f"p{k}_body.png"), body)
            if face_crop is not None or body is not None:
                (age, p_female), = age_gender.predict([face_crop], [body])
                item["age_gender"] = {"age": round(age, 3), "p_female": round(p_female, 5),
                                      "face": face_crop is not None, "body": body is not None}
            if bmi_crop is not None:
                cv2.imwrite(str(out / f"p{k}_bmi.png"), bmi_crop)
                probs, bmi = build.predict([bmi_crop])
                item["bmi"] = {"probs": r(probs[0]), "bmi": round(float(bmi[0]), 3)}
            people.append(item)

        ref = {
            "image": path.name,
            "size": [frame.shape[1], frame.shape[0]],
            "faces": [{"box": r(f.box, 2), "score": round(f.score, 4), "landmarks": r(f.landmarks, 2),
                       "person": f.person_id} for f in faces],
            "people": people,
        }
        (out / "reference.json").write_text(json.dumps(ref, indent=1))
        print(f"{name}: {len(people)} people, {len(faces)} faces, "
              f"{sum(1 for p in people if p['face'])} matched")
        for p in people:
            ag = p.get("age_gender")
            em = p.get("emotion")
            print(f"  #{p['index']} conf {p['conf']:.2f}"
                  + (f"  age {ag['age']:.1f} female {ag['p_female']:.2f}" if ag else "")
                  + (f"  emotion {np.argmax(em['probs'])}" if em else "")
                  + (f"  bmi {p['bmi']['bmi']:.1f}" if p.get("bmi") else ""))


if __name__ == "__main__":
    import ultralytics

    assets = Path(ultralytics.__file__).parent / "assets"
    args = [Path(a) for a in sys.argv[1:]] or [assets / "zidane.jpg", assets / "bus.jpg"]
    main(args)
