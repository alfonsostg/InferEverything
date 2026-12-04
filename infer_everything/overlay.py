"""Drawing of boxes, skeletons and the per-person text panels."""

from __future__ import annotations

import cv2
import numpy as np

from .tracks import Track

SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
]
PALETTE = [
    (255, 178, 29), (49, 210, 207), (10, 249, 72), (23, 204, 146), (134, 219, 61),
    (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0), (147, 69, 52),
    (255, 115, 100), (236, 24, 0), (255, 56, 132), (133, 0, 82), (255, 56, 203),
]
FONT = cv2.FONT_HERSHEY_SIMPLEX
KEYS_HELP = "q quit   p pose   m mesh   b BMI   e ethnicity   t timing   s snapshot   h help"


def color_for(track_id: int) -> tuple[int, int, int]:
    return PALETTE[track_id % len(PALETTE)]


def _panel_size(lines, scale) -> tuple[int, int, int]:
    sizes = [cv2.getTextSize(s, FONT, scale, 1)[0] for s in lines]
    line_h = int(max(h for _, h in sizes) * 1.7)
    return max(w for w, _ in sizes) + 12, line_h * len(lines) + 6, line_h


def _place_panel(size, person_box, face_box, img_shape) -> tuple[int, int]:
    """Top-left corner for a person's panel. Tries above the person box, then beside the
    face, then the bottom of the person box. Falls back to the top of the box."""
    w, h = size
    H, W = img_shape[:2]
    x1, y1, x2, y2 = person_box
    options = [(x1, y1 - h - 4)]
    if face_box is not None:
        fx1, fy1, fx2, fy2 = face_box
        options += [(fx2 + 8, fy1), (fx1 - w - 8, fy1)]
    options += [(x1, y2 - h - 4), (x1, y1 + 4)]
    for x, y in options:
        if 0 <= x and x + w <= W and 0 <= y and y + h <= H:
            return int(x), int(y)
    x, y = options[-1]
    return int(np.clip(x, 0, max(0, W - w))), int(np.clip(y, 0, max(0, H - h)))


def _panel(img, lines, x, y, color, scale, anchor_bottom=False):
    """Text block with a dark translucent background. (x, y) is its top-left corner,
    or its bottom-left corner when anchor_bottom is set."""
    if not lines:
        return
    width, height, line_h = _panel_size(lines, scale)
    if anchor_bottom:
        y -= height
    H, W = img.shape[:2]
    x = int(np.clip(x, 0, max(0, W - width)))
    y = int(np.clip(y, 0, max(0, H - height)))
    roi = img[y : y + height, x : x + width]
    cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0, roi)
    cv2.rectangle(img, (x, y), (x + width, y + height), color, 1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (x + 6, y + (i + 1) * line_h - 2), FONT, scale, (255, 255, 255), 1, cv2.LINE_AA)


def _pct(p: float) -> str:
    return f"{round(100 * p)}%"


def track_lines(t: Track, now: float, show: dict) -> list[str]:
    head = f"#{t.track_id}"
    g, a = t.gender, t.age
    head += f"  {g[0]} {_pct(g[1])}" if g else "  gender ..."
    head += f"  age {a[0]:.0f} +/-{max(a[1], 0.5):.0f}" if a else "  age ..."
    lines = [head]

    emo = t.top_emotion
    if emo:
        va = t.valence_arousal
        lines.append(f"{emo[0]} {_pct(emo[1])}  val {va[0]:+.2f}  aro {va[1]:+.2f}")
    elif t.face is None:
        lines.append("face not visible")

    if show.get("ethnicity", True):
        eth = t.ethnicity
        if eth:
            lines.append(f"{eth[0]} {_pct(eth[1])}")

    if show.get("bmi", True):
        b = t.bmi
        if b:
            lines.append(f"BMI~{b[0]:.0f} {b[1]} (zero-shot)")

    if t.yaw is not None:
        s = f"yaw {t.yaw:+.0f}  pitch {t.pitch:+.0f}"
        s += "  looking" if t.looking_at_camera else ""
        bpm = t.blinks_per_minute(now)
        if bpm is not None:
            s += f"  {bpm:.0f} blinks/min"
        lines.append(s)
    return lines


def draw(frame: np.ndarray, tracks: list[Track], pipeline, now: float, fps: float, show: dict) -> np.ndarray:
    img = frame.copy()
    H, W = img.shape[:2]
    scale = max(0.42, min(0.7, H / 1300))
    thick = max(1, round(H / 500))

    for f in pipeline.unmatched_faces:
        x1, y1, x2, y2 = f.box.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (150, 150, 150), 1)

    for t in tracks:
        color = color_for(t.track_id)
        x1, y1, x2, y2 = t.box.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)

        if show.get("pose", True):
            kp = t.keypoints
            for a, b in SKELETON:
                if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
                    cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), color, thick, cv2.LINE_AA)
            for x, y, c in kp:
                if c > 0.3:
                    cv2.circle(img, (int(x), int(y)), thick + 1, (255, 255, 255), -1, cv2.LINE_AA)

        if t.face is not None:
            fx1, fy1, fx2, fy2 = t.face.box.astype(int)
            cv2.rectangle(img, (fx1, fy1), (fx2, fy2), color, 1)
        if show.get("mesh", False) and t.mesh is not None and t.face is not None:
            for x, y in t.mesh.points[::3]:
                cv2.circle(img, (int(x), int(y)), 1, (220, 220, 220), -1)

        lines = track_lines(t, now, show)
        w, h, _ = _panel_size(lines, scale)
        px, py = _place_panel((w, h), t.box, None if t.face is None else t.face.box, img.shape)
        _panel(img, lines, px, py, color, scale)

    hud = f"{fps:4.1f} fps   {len(tracks)} people   device {pipeline.device}"
    if pipeline.threaded:
        hud += f"   attributes {pipeline.worker_rate:4.1f}/s"
    hud = [hud]
    if show.get("timing", False):
        hud += [f"{k:<11}{v:6.1f} ms" for k, v in sorted(pipeline.timing.items())]
    _panel(img, hud, 8, 8, (200, 200, 200), scale, anchor_bottom=False)
    if show.get("help", True):
        _panel(img, [KEYS_HELP], 8, H - 8, (200, 200, 200), scale * 0.9, anchor_bottom=True)
    return img
