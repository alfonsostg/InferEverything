"""Per-person state. Single-frame estimates are noisy, so every attribute is pooled over
the time a person stays in view."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .detect import Face, Person
from .heads import EMOTIONS, RACES, MeshFace

HISTORY = 40  # samples kept for slowly changing attributes
EMOTION_ALPHA = 0.35  # weight of the newest emotion estimate
POSE_ALPHA = 0.5
BLINK_ON, BLINK_OFF = 0.5, 0.3  # eye-closure hysteresis
BLINK_WINDOW = 60.0  # seconds


@dataclass
class Track:
    track_id: int
    first_seen: float
    last_seen: float
    box: np.ndarray = field(default_factory=lambda: np.zeros(4))
    keypoints: np.ndarray = field(default_factory=lambda: np.zeros((17, 3)))
    face: Face | None = None
    mesh: MeshFace | None = None
    last_run: dict[str, float] = field(default_factory=dict)

    ages: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    female: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    races: deque = field(default_factory=lambda: deque(maxlen=HISTORY))
    builds: deque = field(default_factory=lambda: deque(maxlen=HISTORY // 2))
    bmis: deque = field(default_factory=lambda: deque(maxlen=HISTORY // 2))
    emotion: np.ndarray | None = None
    valence_arousal: np.ndarray | None = None
    yaw: float | None = None
    pitch: float | None = None
    eyes_closed: bool = False
    blink_times: deque = field(default_factory=deque)

    # ------------------------------------------------------------------ updates
    def see(self, person: Person, now: float) -> None:
        # The mesh is kept: in threaded mode the worker refreshes it on its own schedule.
        self.box, self.keypoints, self.face = person.box, person.keypoints, person.face
        self.last_seen = now

    def add_age_gender(self, age: float, p_female: float) -> None:
        self.ages.append(age)
        self.female.append(p_female)

    def add_emotion(self, probs: np.ndarray, va: np.ndarray) -> None:
        if self.emotion is None:
            self.emotion, self.valence_arousal = probs.copy(), va.copy()
        else:
            self.emotion = (1 - EMOTION_ALPHA) * self.emotion + EMOTION_ALPHA * probs
            self.valence_arousal = (1 - EMOTION_ALPHA) * self.valence_arousal + EMOTION_ALPHA * va

    def add_race(self, probs: np.ndarray) -> None:
        self.races.append(probs)

    def add_build(self, probs: np.ndarray, bmi: float) -> None:
        self.builds.append(probs)
        self.bmis.append(bmi)

    def add_mesh(self, mesh: MeshFace, now: float) -> None:
        self.mesh = mesh
        if self.yaw is None:
            self.yaw, self.pitch = mesh.yaw, mesh.pitch
        else:
            self.yaw = (1 - POSE_ALPHA) * self.yaw + POSE_ALPHA * mesh.yaw
            self.pitch = (1 - POSE_ALPHA) * self.pitch + POSE_ALPHA * mesh.pitch
        if not self.eyes_closed and mesh.eye_closure > BLINK_ON:
            self.eyes_closed = True
            self.blink_times.append(now)
        elif self.eyes_closed and mesh.eye_closure < BLINK_OFF:
            self.eyes_closed = False
        while self.blink_times and now - self.blink_times[0] > BLINK_WINDOW:
            self.blink_times.popleft()

    # ------------------------------------------------------------------ summaries
    @property
    def age(self) -> tuple[float, float] | None:
        """Median age and half the interquartile range."""
        if not self.ages:
            return None
        q1, med, q3 = np.percentile(self.ages, [25, 50, 75])
        return float(med), float(q3 - q1) / 2

    @property
    def gender(self) -> tuple[str, float] | None:
        if not self.female:
            return None
        p = float(np.mean(self.female))
        return ("female", p) if p >= 0.5 else ("male", 1 - p)

    @property
    def top_emotion(self) -> tuple[str, float] | None:
        if self.emotion is None:
            return None
        k = int(np.argmax(self.emotion))
        return EMOTIONS[k], float(self.emotion[k])

    @property
    def ethnicity(self) -> tuple[str, float] | None:
        if not self.races:
            return None
        p = np.mean(self.races, axis=0)
        k = int(np.argmax(p))
        return RACES[k], float(p[k])

    @property
    def bmi(self) -> tuple[float, str] | None:
        """Mean BMI estimate and its WHO class."""
        if not self.bmis:
            return None
        value = float(np.mean(self.bmis))
        return value, who_class(value)

    def blinks_per_minute(self, now: float) -> float | None:
        span = min(now - self.first_seen, BLINK_WINDOW)
        if span < 10.0 or self.yaw is None:
            return None
        return len(self.blink_times) * 60.0 / span

    @property
    def looking_at_camera(self) -> bool | None:
        if self.yaw is None:
            return None
        return abs(self.yaw) < 15 and abs(self.pitch) < 15

    def summary(self, now: float) -> dict:
        def r(x, nd=2):
            return None if x is None else round(x, nd)

        age, gender, emo = self.age, self.gender, self.top_emotion
        eth, bmi = self.ethnicity, self.bmi
        return {
            "id": self.track_id,
            "seconds_in_view": r(now - self.first_seen, 1),
            "age": r(age[0], 1) if age else None,
            "age_iqr_half": r(age[1], 1) if age else None,
            "gender": gender[0] if gender else None,
            "gender_conf": r(gender[1]) if gender else None,
            "emotion": emo[0] if emo else None,
            "emotion_conf": r(emo[1]) if emo else None,
            "valence": r(float(self.valence_arousal[0])) if self.valence_arousal is not None else None,
            "arousal": r(float(self.valence_arousal[1])) if self.valence_arousal is not None else None,
            "ethnicity": eth[0] if eth else None,
            "ethnicity_conf": r(eth[1]) if eth else None,
            "bmi_zero_shot": r(bmi[0], 1) if bmi else None,
            "build": bmi[1] if bmi else None,
            "yaw": r(self.yaw, 1),
            "pitch": r(self.pitch, 1),
            "blinks_per_min": r(self.blinks_per_minute(now), 1),
            "samples": {"age_gender": len(self.ages), "ethnicity": len(self.races), "bmi": len(self.bmis)},
        }


class TrackStore:
    def __init__(self, ttl: float = 2.0):
        self.ttl = ttl
        self.tracks: dict[int, Track] = {}

    def sync(self, persons: list[Person], now: float) -> list[Track]:
        visible = []
        for person in persons:
            track = self.tracks.get(person.track_id)
            if track is None:
                track = self.tracks[person.track_id] = Track(person.track_id, now, now)
            track.see(person, now)
            visible.append(track)
        for tid in [t for t, tr in self.tracks.items() if now - tr.last_seen > self.ttl]:
            del self.tracks[tid]
        return visible


def who_class(bmi: float) -> str:
    if bmi < 18.5:
        return "underweight"
    if bmi < 25:
        return "normal"
    if bmi < 30:
        return "overweight"
    return "obese"


def is_due(track: Track, head: str, now: float, interval: float) -> bool:
    return now - track.last_run.get(head, -math.inf) >= interval
