"""MediaPipe Pose Landmarker wrapper. Downloads the model on first use."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as tasks
from mediapipe.tasks.python import vision

URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
       "pose_landmarker_{0}/float16/latest/pose_landmarker_{0}.task")
BONES = [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS]


def model_path(kind: str = "lite", folder: str | Path = "models") -> Path:
    path = Path(folder) / f"pose_landmarker_{kind}.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {path.name} ...")
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(URL.format(kind), partial)
        partial.replace(path)
    return path


class PoseEstimator:
    def __init__(self, kind: str = "lite"):
        options = vision.PoseLandmarkerOptions(
            base_options=tasks.BaseOptions(model_asset_buffer=model_path(kind).read_bytes()),
            running_mode=vision.RunningMode.VIDEO)
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def __call__(self, frame: np.ndarray, timestamp_ms: int) -> np.ndarray | None:
        """Landmarks (33, 4) as x, y, z, visibility with x and y from 0 to 1, or None."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        poses = self._landmarker.detect_for_video(image, timestamp_ms).pose_landmarks
        if not poses:
            return None
        return np.array([(p.x, p.y, p.z, p.visibility) for p in poses[0]])

    def close(self) -> None:
        self._landmarker.close()


def draw_skeleton(frame: np.ndarray, landmarks: np.ndarray, min_visibility: float = 0.5) -> None:
    height, width = frame.shape[:2]
    thickness = max(2, width // 300)
    points = [(round(x * width), round(y * height)) for x, y in landmarks[:, :2]]
    visible = landmarks[:, 3] >= min_visibility
    for a, b in BONES:
        if visible[a] and visible[b]:
            cv2.line(frame, points[a], points[b], (230, 190, 60), thickness, cv2.LINE_AA)
    for i, point in enumerate(points):
        if visible[i]:
            cv2.circle(frame, point, thickness + 1, (255, 255, 255), -1, cv2.LINE_AA)
