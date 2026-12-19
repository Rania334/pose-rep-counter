"""Joint angles and repetition counting."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# MediaPipe Pose landmark numbers, as (left, right)
SHOULDER, ELBOW, WRIST = (11, 12), (13, 14), (15, 16)
HIP, KNEE, ANKLE = (23, 24), (25, 26), (27, 28)


@dataclass(frozen=True)
class Exercise:
    """One repetition: the angle at `joint` goes from `start` past `target` and back."""
    name: str
    joint: tuple  # three (left, right) landmark pairs; the angle is at the middle one
    start: float
    target: float


EXERCISES = {
    "squat": Exercise("squat", (HIP, KNEE, ANKLE), start=160, target=100),
    "curl": Exercise("curl", (SHOULDER, ELBOW, WRIST), start=150, target=50),
    "arm-raise": Exercise("arm-raise", (HIP, SHOULDER, ELBOW), start=30, target=85),
}


def angle(a, b, c) -> float:
    """Angle at b in degrees (0 to 180). Points must be in pixels, not normalised units."""
    ba, bc = np.subtract(a, b).astype(float), np.subtract(c, b).astype(float)
    length = np.linalg.norm(ba) * np.linalg.norm(bc)
    if length == 0:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(ba @ bc / length, -1, 1))))


def joint_angle(landmarks: np.ndarray, size: tuple[int, int], exercise: Exercise,
                min_visibility: float = 0.5) -> float | None:
    """Angle on the side of the body the camera sees best, or None if neither side is visible."""
    sides = [[pair[side] for pair in exercise.joint] for side in (0, 1)]
    best = max(sides, key=lambda ids: landmarks[ids, 3].min())
    if landmarks[best, 3].min() < min_visibility:
        return None
    value = angle(*(landmarks[best, :2] * np.array(size)))
    return None if np.isnan(value) else value


@dataclass
class RepCounter:
    """Counts full repetitions with two thresholds, so jitter near one cannot add reps."""
    exercise: Exercise
    count: int = 0
    best_angle: float | None = None                    # furthest angle in the current rep
    depths: list[float] = field(default_factory=list)  # furthest angle of each finished rep
    _stage: str = "waiting"                            # waiting -> ready -> reached -> ready

    @property
    def stage(self) -> str:
        return self._stage

    def update(self, value: float | None) -> bool:
        """Feed one angle. Returns True on the frame that completes a repetition."""
        if value is None:
            return False
        closing = self.exercise.target < self.exercise.start
        at_start = value >= self.exercise.start if closing else value <= self.exercise.start
        at_target = value <= self.exercise.target if closing else value >= self.exercise.target

        if self._stage != "waiting":
            further = min if closing else max
            self.best_angle = value if self.best_angle is None else further(self.best_angle, value)
        if at_start:
            finished = self._stage == "reached"
            if finished:
                self.count += 1
                self.depths.append(round(self.best_angle, 1))
            self._stage, self.best_angle = "ready", None
            return finished
        if at_target and self._stage == "ready":
            self._stage = "reached"
        return False
