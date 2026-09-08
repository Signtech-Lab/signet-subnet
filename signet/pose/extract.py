"""Reference pose extraction.

The validator runs this once per round over the held-out clips to produce the
reference keypoints that DTW-PA-MPJPE scores submissions against. The reference
a miner may run the same code in the network's runtime to satisfy the pose output
requirement. Both must produce the same thing from the same clip, so the
detector configuration is fixed here rather than exposed as tuning.

This module is the only place in the package that imports MediaPipe or OpenCV.
Everything downstream reads the plain array it returns, which is why validators
re-scoring a published round from stored poses need neither dependency.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from signet.pose.layout import (
    FACE_CANONICAL,
    FACE_SLICE,
    LEFT_HAND_SLICE,
    N_CHANNELS,
    N_HAND,
    N_LANDMARKS,
    N_POSE,
    POSE_SLICE,
    RIGHT_HAND_SLICE,
)

DEFAULT_MODEL_PATH = os.environ.get(
    "SIGNET_HOLISTIC_MODEL",
    os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "models", "holistic_landmarker.task"),
)


@dataclass(frozen=True)
class ExtractorConfig:
    """Detector settings.

    These are consensus-adjacent: the validator's reference keypoints and a
    miner's emitted pose are compared directly, so both sides run these values.
    Treat a change here as a scoring-specification change.
    """

    model_path: str = DEFAULT_MODEL_PATH
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    #: Cap the long edge before detection. ``None`` means native resolution.
    #: Hands are detected from ROI crops of the full frame, so downscaling costs
    #: handshape fidelity; only set this when throughput matters more.
    max_long_edge: int | None = None


def _iter_frames(video_path: str, max_long_edge: int | None) -> Iterator[np.ndarray]:
    """Yield RGB frames from a video file, optionally downscaled."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise OSError(f"cannot open video: {video_path}")
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if max_long_edge is not None:
                h, w = frame_bgr.shape[:2]
                long_edge = max(h, w)
                if long_edge > max_long_edge:
                    s = max_long_edge / long_edge
                    frame_bgr = cv2.resize(
                        frame_bgr, (int(round(w * s)), int(round(h * s))),
                        interpolation=cv2.INTER_AREA,
                    )
            yield cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def video_fps(video_path: str) -> float:
    """Native frame rate, which the pose contract is defined against."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()
    if not fps or fps <= 0:
        # Timestamps derive from this and reference keypoints from the
        # timestamps; a guessed rate would change consensus output silently.
        raise OSError(f"cannot read the frame rate of {video_path}")
    return fps


class HolisticExtractor:
    """Emits contract-shaped ``[T, 543, 4]`` arrays from video files.

    MediaPipe's VIDEO running mode carries ROI tracking state across frames, so
    a landmarker instance belongs to one clip. ``extract`` rebuilds the graph per
    clip: that costs about 100 ms but guarantees clip N's output cannot depend on
    clip N-1 having been processed first — which is exactly what the determinism
    gate tests, and what would otherwise make a round's scores depend on the
    order the validator happened to iterate in.
    """

    def __init__(self, config: ExtractorConfig | None = None):
        self.config = config or ExtractorConfig()
        if not os.path.exists(self.config.model_path):
            raise FileNotFoundError(
                f"holistic model bundle not found at {self.config.model_path}; "
                "run scripts/fetch_models.sh"
            )
        # Silence per-graph glog chatter; over a 300-clip round it drowns out
        # everything the operator actually needs to see.
        os.environ.setdefault("GLOG_minloglevel", "2")

    def _new_landmarker(self):
        from mediapipe.tasks.python import BaseOptions, vision

        return vision.HolisticLandmarker.create_from_options(
            vision.HolisticLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self.config.model_path),
                running_mode=vision.RunningMode.VIDEO,
                min_face_detection_confidence=self.config.min_detection_confidence,
                min_face_landmarks_confidence=self.config.min_presence_confidence,
                min_face_suppression_threshold=0.3,
                min_pose_detection_confidence=self.config.min_detection_confidence,
                min_pose_landmarks_confidence=self.config.min_presence_confidence,
                min_pose_suppression_threshold=0.3,
                min_hand_landmarks_confidence=self.config.min_detection_confidence,
                output_face_blendshapes=False,
                output_segmentation_mask=False,
            )
        )

    def extract(self, video_path: str) -> np.ndarray:
        """Extract one clip. Returns float32 ``[T, 543, 4]``."""
        import mediapipe as mp

        fps = video_fps(video_path)
        landmarker = self._new_landmarker()
        frames: list[np.ndarray] = []
        try:
            for i, rgb in enumerate(_iter_frames(video_path, self.config.max_long_edge)):
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                # Timestamps must strictly increase, and must be derived from the
                # clip's own frame rate so the same file always yields the same
                # stamps regardless of how fast the host processed it.
                result = landmarker.detect_for_video(image, int(round(i * 1000.0 / fps)))
                frames.append(self._landmarks_from_result(result))
        finally:
            # MediaPipe's landmarker raises from its own destructor during
            # interpreter teardown; a close() failure here must not mask a real
            # extraction error from the loop above.
            with contextlib.suppress(Exception):
                landmarker.close()

        if not frames:
            raise ValueError(f"video decoded to zero frames: {video_path}")
        return np.stack(frames).astype(np.float32)

    @staticmethod
    def _landmarks_from_result(result) -> np.ndarray:
        """Flatten one MediaPipe result into ``[543, 4]``, zero-filling absent parts."""
        out = np.zeros((N_LANDMARKS, N_CHANNELS), dtype=np.float32)

        pose = getattr(result, "pose_landmarks", None)
        if pose:
            for i, lm in enumerate(pose[:N_POSE]):
                out[POSE_SLICE.start + i] = (lm.x, lm.y, lm.z, lm.visibility or 0.0)

        face = getattr(result, "face_landmarks", None)
        if face:
            # Drop the 10 trailing iris points; the contract is the canonical 468.
            for i, lm in enumerate(face[:FACE_CANONICAL]):
                out[FACE_SLICE.start + i] = (lm.x, lm.y, lm.z, 1.0)

        for part, sl in (
            (getattr(result, "left_hand_landmarks", None), LEFT_HAND_SLICE),
            (getattr(result, "right_hand_landmarks", None), RIGHT_HAND_SLICE),
        ):
            if not part:
                continue  # leave zero-filled: c == 0 marks the part absent
            for i, lm in enumerate(part[:N_HAND]):
                out[sl.start + i] = (lm.x, lm.y, lm.z, 1.0)

        return out

