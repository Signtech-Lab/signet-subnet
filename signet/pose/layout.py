"""The 543-landmark pose contract.

The layout the shared extractor emits, for models that use keypoints
internally. It is **not** a submission contract: nothing sends pose to a
validator, and nothing scores it, the keypoint component was removed in spec 4
along with the R11 gate and the DTW-PA-MPJPE metric. It is defined here once so
that a model using keypoints and the extractor producing them agree on one
layout.

Layout, in concatenation order::

    [  0:  33)  pose        33 landmarks   (BlazePose full-body)
    [ 33: 501)  face       468 landmarks   (canonical FaceMesh)
    [501: 522)  left hand   21 landmarks
    [522: 543)  right hand  21 landmarks

MediaPipe's Holistic task emits 478 face landmarks: the canonical 468 FaceMesh
points followed by 10 iris refinement points. The contract keeps the first 468
and drops the iris block. Iris position does not carry sign meaning, and 468 is
the layout every MediaPipe-derived public corpus is expressed in: fixing the
contract to it means a miner can feed public keypoint data straight in.

Coordinates: ``x`` and ``y`` are image-normalised to [0, 1] against the clip's
own dimensions, so pose is resolution-independent. ``z`` is MediaPipe's depth
estimate and is carried because the contract carries it, not because it is
reliable: no scoring component reads it.

The ``c`` channel is a Signet definition, because MediaPipe reports visibility
only for body landmarks. It is the body landmark's visibility for pose points,
1.0 for face and hand points belonging to a part detected on that frame, and 0.0
for every landmark of a part that was not detected, with x/y/z zero-filled. A
validator can therefore distinguish "hand absent" from "hand at the origin", and
a model can mask on the same signal.

Nothing here constrains a miner's *internal* representation. A submission may
use RTMPose, OpenPose, a learned latent, or no explicit pose at all, as long as
a submission emits this layout.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Landmark counts and slices (contract-fixed; do not reorder)
# ---------------------------------------------------------------------------

N_POSE = 33
N_FACE = 468
N_HAND = 21
N_LANDMARKS = N_POSE + N_FACE + 2 * N_HAND  # 543

POSE_SLICE = slice(0, 33)
FACE_SLICE = slice(33, 501)
LEFT_HAND_SLICE = slice(501, 522)
RIGHT_HAND_SLICE = slice(522, 543)

#: Channel indices within each landmark.
X, Y, Z, C = 0, 1, 2, 3
N_CHANNELS = 4

#: MediaPipe emits 468 canonical FaceMesh points then 10 iris points; keep the
#: former. Named rather than inlined so the extractor and any converter agree.
FACE_CANONICAL = 468

# ---------------------------------------------------------------------------
# Named BlazePose indices
# ---------------------------------------------------------------------------
#
# Used for body-frame normalisation in the pose metric and for signer framing.

POSE_NOSE = 0
POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER = 11, 12
POSE_LEFT_ELBOW, POSE_RIGHT_ELBOW = 13, 14
POSE_LEFT_WRIST, POSE_RIGHT_WRIST = 15, 16
POSE_LEFT_HIP, POSE_RIGHT_HIP = 23, 24

#: The body and hand landmarks, without the face mesh.
#:
#: Face mesh is 468 of the 543 points, so a model that weights landmarks evenly
#: takes most of its signal from facial geometry that barely moves, while the
#: hands, where the lexical content of a sign lives, wash out at under 8% of the
#: total. The reference model reads this subset for that reason. Nothing is
#: scored over it: the keypoint component was retired in spec 4.
BODY_HAND_LANDMARKS: tuple[int, ...] = (
    tuple(range(POSE_SLICE.start, POSE_SLICE.stop))
    + tuple(range(LEFT_HAND_SLICE.start, LEFT_HAND_SLICE.stop))
    + tuple(range(RIGHT_HAND_SLICE.start, RIGHT_HAND_SLICE.stop))
)


class PoseLayoutError(ValueError):
    """A pose payload did not conform to this layout.

    No longer a rejection: R11 was retired with the keypoint component in spec 4.
    Raised for a model that validates its own internal keypoints, and by the
    extractor's own tests.
    """


def validate_pose(pose, n_frames_expected: int | None = None) -> None:
    """Raise ``PoseLayoutError`` unless ``pose`` conforms.

    Accepts a nested list (as parsed from the runner's JSONL) or a numpy array.
    Kept dependency-free on the list path so it can run without numpy, which is
    what lets the miner-side tooling import it without a tensor stack.
    """
    shape = getattr(pose, "shape", None)
    if shape is not None:
        if len(shape) != 3:
            raise PoseLayoutError(f"pose must be [T, {N_LANDMARKS}, {N_CHANNELS}]; got ndim={len(shape)}")
        n_frames, n_landmarks, n_channels = shape
    else:
        if not isinstance(pose, list) or not pose:
            raise PoseLayoutError("pose must be a non-empty sequence of frames")
        n_frames = len(pose)
        first = pose[0]
        if not isinstance(first, list):
            raise PoseLayoutError("each frame must be a list of landmarks")
        n_landmarks = len(first)
        if n_landmarks and not isinstance(first[0], (list, tuple)):
            raise PoseLayoutError("each landmark must be a [x, y, z, c] sequence")
        n_channels = len(first[0]) if n_landmarks else 0

    if n_frames == 0:
        raise PoseLayoutError("pose sequence is empty")
    if n_landmarks != N_LANDMARKS:
        raise PoseLayoutError(f"expected {N_LANDMARKS} landmarks per frame, got {n_landmarks}")
    if n_channels != N_CHANNELS:
        raise PoseLayoutError(f"expected {N_CHANNELS} channels per landmark, got {n_channels}")

    # Ragged frames are the common failure when a miner concatenates parts
    # conditionally, and they would otherwise surface much later as a confusing
    # numpy error inside the metric.
    if shape is None:
        for i, frame in enumerate(pose):
            if not isinstance(frame, list) or len(frame) != N_LANDMARKS:
                raise PoseLayoutError(f"frame {i} has {len(frame)} landmarks, expected {N_LANDMARKS}")

    if n_frames_expected is not None and n_frames != n_frames_expected:
        raise PoseLayoutError(
            f"pose has {n_frames} frames, clip has {n_frames_expected}; "
            "pose must be emitted at the clip's native frame rate"
        )
