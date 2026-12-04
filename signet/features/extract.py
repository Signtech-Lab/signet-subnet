"""One clip in, the architecture's input features out.

Per kept frame (``signet.features.video``): MediaPipe landmarks, then the face
and hand crops through DINOv2 and the pose through ``normalise_pose``
(``signet.features.crops``). A stream not found in a frame repeats its last
value; before its first detection it is a black crop (hands, face) or zeros
(pose), as in SHuBERT.

Features are stored as float16. Rounding to half precision is part of the
definition: two machines whose float32 features differ in the last bits (a
different CPU, a GPU instead of a CPU) almost always round to the same values,
so validators feed the models the same numbers. Miners extract their training
data with this same code (``signet miner features``) to train on exactly what
validators will score with.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from signet.features import assets, crops
from signet.model.config import FPS, MAX_FRAMES, STREAM_DIMS, STREAMS

log = logging.getLogger(__name__)

FEATURES_FORMAT = "signet-features/1"
DINO_BATCH = 64


class Extractor:
    """Holds the landmarkers and the two DINOv2 models for many clips."""

    def __init__(self, directory: Path, *, device: str | None = None, verify: bool = True):
        from signet.evaluation.metricx import deterministic_torch
        from signet.features import dinov2
        from signet.features.landmarks import Landmarkers

        # TF32 off and deterministic kernels, as validators extract: on an
        # Ampere or newer GPU, cuDNN would otherwise run DINOv2's patch
        # convolution in TF32 and a miner's training features would not be the
        # ones validators compute.
        torch = deterministic_torch()
        if verify:
            assets.check(directory)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.landmarkers = Landmarkers(directory / assets.POSE_MODEL, directory / assets.HAND_MODEL,
                                       directory / assets.FACE_MODEL)
        self.dino_face = dinov2.load(directory / assets.DINO_FACE, self.device)
        self.dino_hand = dinov2.load(directory / assets.DINO_HAND, self.device)
        mean = torch.tensor(dinov2.MEAN).view(1, 3, 1, 1)
        std = torch.tensor(dinov2.STD).view(1, 3, 1, 1)
        self._norm = (mean.to(self.device), std.to(self.device))

    def close(self) -> None:
        self.landmarkers.close()

    def __enter__(self) -> Extractor:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _embed(self, model, images: list[np.ndarray]) -> np.ndarray:
        import torch

        out = []
        mean, std = self._norm
        with torch.inference_mode():
            for start in range(0, len(images), DINO_BATCH):
                batch = np.stack(images[start:start + DINO_BATCH])
                x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                out.append(model((x - mean) / std).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 384), dtype=np.float32)

    def extract(self, video: Path) -> dict[str, np.ndarray]:
        """The four streams of one clip, float16, (frames, width) each."""
        from signet.features.video import frames

        face, left, right, pose = [], [], [], []
        last = {"face": None, "left": None, "right": None, "pose": None}
        for frame in frames(video, fps=FPS, max_frames=MAX_FRAMES):
            height, width = frame.shape[:2]
            found = self.landmarkers.detect(frame)
            body = found.pose
            values = crops.normalise_pose(body) if body is not None else None
            if values is not None:
                last["pose"] = values
            pose.append(last["pose"])
            lh = rh = fc = None
            if body is not None:
                lh, rh = crops.match_hands(body, found.hands)
                fc = crops.match_face(body, found.faces)
            for key, points, scale, sink in (("left", lh, crops.HAND_SCALE, left),
                                             ("right", rh, crops.HAND_SCALE, right),
                                             ("face", fc, crops.FACE_SCALE, face)):
                box = crops.square_box(points, width, height, scale) if points is not None else None
                if box is not None:
                    last[key] = crops.crop(frame, box)
                sink.append(last[key])
        streams = {
            "face": self._embed(self.dino_face, [c if c is not None else crops.black() for c in face]),
            "left_hand": self._embed(self.dino_hand, [c if c is not None else crops.black() for c in left]),
            "right_hand": self._embed(self.dino_hand, [c if c is not None else crops.black() for c in right]),
            "body_posture": np.array([p if p is not None else np.zeros(STREAM_DIMS["body_posture"])
                                      for p in pose], dtype=np.float64).reshape(-1, 14),
        }
        return {name: streams[name].astype(np.float16) for name in STREAMS}


def check_features(streams: dict[str, np.ndarray]) -> int:
    """The frame count of a valid feature set; raises ValueError otherwise."""
    if set(streams) != set(STREAMS):
        raise ValueError(f"feature streams must be {list(STREAMS)}")
    lengths = {s: streams[s].shape[0] for s in STREAMS}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"streams differ in length: {lengths}")
    frames_ = next(iter(lengths.values()))
    if not 1 <= frames_ <= MAX_FRAMES:
        raise ValueError(f"{frames_} frames; must be 1..{MAX_FRAMES}")
    for s in STREAMS:
        if streams[s].shape != (frames_, STREAM_DIMS[s]) or streams[s].dtype != np.float16:
            raise ValueError(f"{s}: shape {streams[s].shape} dtype {streams[s].dtype}")
        if not np.isfinite(streams[s].astype(np.float32)).all():
            raise ValueError(f"{s}: not finite")
    return frames_


def save(path: Path, streams: dict[str, np.ndarray], *, source_sha256: str | None = None) -> Path:
    from safetensors.numpy import save_file

    check_features(streams)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    # One metadata key: safetensors orders several differently from run to run.
    metadata = {"signet": json.dumps({"format": FEATURES_FORMAT, "source_sha256": source_sha256},
                                     sort_keys=True)}
    save_file({s: np.ascontiguousarray(streams[s]) for s in STREAMS}, str(tmp), metadata=metadata)
    tmp.replace(path)
    return path


def load(path: Path) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file

    streams = load_file(str(path))
    check_features(streams)
    return streams


def _sha256(path: Path) -> str:
    return assets.file_sha256(path)


def extract_many(extractor: Extractor, videos: list[tuple[Path, Path]], *,
                 progress: Callable[[int, int], None] | None = None) -> None:
    """(video, features file) pairs; skips a features file already made from the same video."""
    from safetensors import safe_open

    for done, (video, out) in enumerate(videos):
        source = _sha256(video)
        if out.is_file():
            try:
                with safe_open(str(out), "np") as fh:
                    meta = json.loads((fh.metadata() or {}).get("signet", "{}"))
                if meta.get("source_sha256") == source:
                    continue
            except Exception:  # noqa: BLE001 - a broken cache file is redone
                pass
        save(out, extractor.extract(video), source_sha256=source)
        if progress:
            progress(done + 1, len(videos))


# Workers for `signet miner features`. They live here, not in the script: the
# CLI runs scripts with exec(), and a spawned worker can only find functions
# that belong to an importable module.
_worker_extractor: Extractor | None = None


def _worker_init(directory: str, device: str | None) -> None:
    global _worker_extractor
    _worker_extractor = Extractor(Path(directory), device=device)


def _worker_one(pair: tuple[str, str]) -> tuple[str, str | None]:
    try:
        extract_many(_worker_extractor, [(Path(pair[0]), Path(pair[1]))])
        return pair[0], None
    except Exception as exc:  # noqa: BLE001 - one bad video must not stop the rest
        return pair[0], f"{type(exc).__name__}: {exc}"


def extract_files(pairs: list[tuple[Path, Path]], directory: Path, *, device: str | None = None,
                  workers: int = 1) -> Iterator[tuple[str, str | None]]:
    """(video, features file) pairs -> (video, error or None) as each finishes.

    One worker runs in this process; more each hold their own landmarkers and
    DINOv2 models in a spawned process.
    """
    jobs = [(str(v), str(o)) for v, o in pairs]
    if workers <= 1:
        _worker_init(str(directory), device)
        try:
            yield from map(_worker_one, jobs)
        finally:
            _worker_extractor.close()
        return
    import multiprocessing

    with multiprocessing.get_context("spawn").Pool(
            workers, initializer=_worker_init, initargs=(str(directory), device)) as pool:
        yield from pool.imap_unordered(_worker_one, jobs)


def stream_hash(streams: dict[str, np.ndarray]) -> str:
    """SHA-256 over the four streams' bytes, for comparing extractions."""
    digest = hashlib.sha256()
    for name in STREAMS:
        digest.update(np.ascontiguousarray(streams[name]).tobytes())
    return digest.hexdigest()
