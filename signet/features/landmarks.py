"""MediaPipe landmarkers, run on one frame at a time.

IMAGE mode only: VIDEO and LIVE_STREAM modes track across frames and Google
documents them as non-deterministic, and a frame's result must not depend on
which frames came before it. CPU delegate, fixed confidence thresholds, pinned
model files (``signet.features.assets``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# MediaPipe/LiteRT log every model load at INFO and warn about sparse tensors.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

NUM_HANDS = 4
NUM_FACES = 2
MIN_POSE_CONFIDENCE = 0.5
MIN_HAND_CONFIDENCE = 0.1
MIN_FACE_CONFIDENCE = 0.3


@dataclass
class FrameLandmarks:
    pose: np.ndarray | None              # (33, 2)
    hands: list[np.ndarray]              # each (21, 2)
    faces: list[np.ndarray]              # each (478, 2)


def _xy(landmarks) -> np.ndarray:
    return np.array([(p.x, p.y) for p in landmarks], dtype=np.float64)


class Landmarkers:
    def __init__(self, pose_model: Path, hand_model: Path, face_model: Path):
        from mediapipe.tasks.python import BaseOptions, vision

        cpu = BaseOptions.Delegate.CPU
        image = vision.RunningMode.IMAGE
        self._pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model), delegate=cpu),
            running_mode=image, num_poses=1, min_pose_detection_confidence=MIN_POSE_CONFIDENCE,
            min_pose_presence_confidence=MIN_POSE_CONFIDENCE))
        self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_model), delegate=cpu),
            running_mode=image, num_hands=NUM_HANDS,
            min_hand_detection_confidence=MIN_HAND_CONFIDENCE,
            min_hand_presence_confidence=MIN_HAND_CONFIDENCE))
        self._faces = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model), delegate=cpu),
            running_mode=image, num_faces=NUM_FACES,
            min_face_detection_confidence=MIN_FACE_CONFIDENCE,
            min_face_presence_confidence=MIN_FACE_CONFIDENCE))

    def detect(self, frame: np.ndarray) -> FrameLandmarks:
        """Landmarks of one RGB frame."""
        import mediapipe as mp

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
        pose = self._pose.detect(image).pose_landmarks
        hands = self._hands.detect(image).hand_landmarks
        faces = self._faces.detect(image).face_landmarks
        return FrameLandmarks(_xy(pose[0]) if pose else None,
                              [_xy(h) for h in hands or []], [_xy(f) for f in faces or []])

    def close(self) -> None:
        for landmarker in (self._pose, self._hands, self._faces):
            landmarker.close()

    def __enter__(self) -> Landmarkers:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
