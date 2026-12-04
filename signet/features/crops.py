"""From landmarks to the inputs of the feature extractors: crops and pose.

Pure geometry on MediaPipe's normalised landmarks (x, y in 0..1 of the frame's
width and height), following SHuBERT's pipeline:

* **Pose**: nose, shoulders, elbows and wrists (MediaPipe pose indices 0 and
  11-16), mapped into a "signing space" measured in head units (half the
  shoulder width): 6 units wide centred on the nose, 7 tall from half a unit
  above the left eye; then centred on 0. 14 values per frame.
* **Hands**: each detected hand is matched to a body side by the distance from
  its wrist (hand landmark 0) to the pose's wrist on that side; a hand further
  than HAND_MATCH_DISTANCE from both is ignored, and one hand never serves both
  sides. Square box around the hand's landmarks, HAND_SCALE times their extent.
* **Face**: the detected face whose nose tip is nearest the pose's nose. Square
  box, FACE_SCALE times the landmarks' extent.

Boxes are moved inside the frame where they stick out, cropped, and resized to
224 x 224 with area interpolation.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

POSE_POINTS = (0, 11, 12, 13, 14, 15, 16)      # nose, L/R shoulder, L/R elbow, L/R wrist
LEFT_EYE, NOSE, LEFT_SHOULDER, RIGHT_SHOULDER = 2, 0, 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16
FACE_NOSE_TIP = 1
HAND_MATCH_DISTANCE = 0.1
HAND_SCALE = 1.5
FACE_SCALE = 1.2
CROP_SIZE = 224

Landmarks = np.ndarray      # (points, 2): x, y normalised


def normalise_pose(pose: Landmarks) -> np.ndarray | None:
    """The 14 pose values for one frame, or None when the shoulders coincide."""
    left_shoulder, right_shoulder = pose[LEFT_SHOULDER], pose[RIGHT_SHOULDER]
    head_unit = float(np.linalg.norm(right_shoulder - left_shoulder)) / 2.0
    if not np.isfinite(head_unit) or head_unit <= 1e-6:
        return None
    width, height = 6.0 * head_unit, 7.0 * head_unit
    top = pose[LEFT_EYE][1] - 0.5 * head_unit
    left = pose[NOSE][0] - width / 2.0
    points = pose[list(POSE_POINTS)]
    x = (points[:, 0] - left) / width - 0.5
    y = (points[:, 1] - top) / height - 0.5
    return np.stack([x, y], axis=1).reshape(-1).astype(np.float64)


def match_hands(pose: Landmarks, hands: Sequence[Landmarks]) -> tuple[Landmarks | None, Landmarks | None]:
    """(left, right) hand landmarks for one frame, by wrist distance."""
    if not hands:
        return None, None
    wrists = np.array([h[0] for h in hands])
    distances = {side: np.linalg.norm(wrists - pose[index], axis=1)
                 for side, index in (("left", LEFT_WRIST), ("right", RIGHT_WRIST))}
    choice: dict[str, int | None] = {}
    for side, d in distances.items():
        best = int(np.argmin(d))
        choice[side] = best if d[best] < HAND_MATCH_DISTANCE else None
    if choice["left"] is not None and choice["left"] == choice["right"]:
        shared = choice["left"]
        loser = "right" if distances["left"][shared] <= distances["right"][shared] else "left"
        choice[loser] = None
    return tuple(hands[choice[s]] if choice[s] is not None else None   # type: ignore[return-value]
                 for s in ("left", "right"))


def match_face(pose: Landmarks, faces: Sequence[Landmarks]) -> Landmarks | None:
    if not faces:
        return None
    distances = [float(np.linalg.norm(f[FACE_NOSE_TIP] - pose[NOSE])) for f in faces]
    return faces[int(np.argmin(distances))]


def square_box(points: Landmarks, width: int, height: int, scale: float) -> tuple[int, int, int, int] | None:
    """(x, y, w, h) in pixels: a square around the points, inside the frame."""
    pixels = np.stack([np.floor(points[:, 0] * width), np.floor(points[:, 1] * height)], axis=1)
    pixels = pixels.astype(np.int64)
    center = pixels.mean(axis=0).astype(np.int64)
    extent = int(max(pixels[:, 0].max() - pixels[:, 0].min() + 1,
                     pixels[:, 1].max() - pixels[:, 1].min() + 1))
    pad = int((scale - 1.0) * extent / 2)
    size = extent + 2 * pad
    x = int(center[0]) - extent // 2 - pad
    y = int(center[1]) - extent // 2 - pad
    x = max(min(x, width - size), 0)
    y = max(min(y, height - size), 0)
    w, h = min(size, width - x), min(size, height - y)
    if w < 2 or h < 2:
        return None
    return x, y, w, h


def crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    import cv2

    x, y, w, h = box
    return cv2.resize(frame[y:y + h, x:x + w], (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def black() -> np.ndarray:
    return np.zeros((CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8)
