"""The feature extractors' files: where they come from, and their pins.

Five files, set up once per machine with ``signet validator extractors``:

* MediaPipe's pose, hand and face landmarker models (Apache-2.0), from Google's
  versioned URLs, used as downloaded.
* SHuBERT's DINOv2 face and hand extractors (MIT), published only as training
  pickles. They are read with ``signet.common.torch_checkpoint`` (nothing in
  them is run) and written as safetensors holding the backbone alone.

Every download is checked against its source SHA-256 before it is opened, and
every file written against ``FEATURE_FILES_SHA256`` in
``signet.common.constants``. Extraction refuses to run on anything else:
validators that extracted with different files would score different inputs.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

from signet.common import constants as C

log = logging.getLogger(__name__)

_MEDIAPIPE = "https://storage.googleapis.com/mediapipe-models"
_SHUBERT = "https://huggingface.co/ShesterG/SHuBERT/resolve/578a0233e770c8ce4dc75d859b91fdea7c34f5aa"

POSE_MODEL = "pose_landmarker_full.task"
HAND_MODEL = "hand_landmarker.task"
FACE_MODEL = "face_landmarker.task"
DINO_FACE = "dinov2_face.safetensors"
DINO_HAND = "dinov2_hand.safetensors"


@dataclass(frozen=True)
class Source:
    name: str            # the file written
    url: str
    sha256: str          # of the download
    size: int
    convert: bool = False   # a DINOv2 training checkpoint -> safetensors


SOURCES: tuple[Source, ...] = (
    Source(POSE_MODEL, f"{_MEDIAPIPE}/pose_landmarker/pose_landmarker_full/float16/1/{POSE_MODEL}",
           "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1", 9398198),
    Source(HAND_MODEL, f"{_MEDIAPIPE}/hand_landmarker/hand_landmarker/float16/1/{HAND_MODEL}",
           "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1", 7819105),
    Source(FACE_MODEL, f"{_MEDIAPIPE}/face_landmarker/face_landmarker/float16/1/{FACE_MODEL}",
           "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff", 3758596),
    Source(DINO_FACE, f"{_SHUBERT}/models/dinov2face.pth",
           "ebf07e5720a2ccbee559a89f2a8afd7b85ba14bf9ff156842cefb3de5be59bcb", 112850895, True),
    Source(DINO_HAND, f"{_SHUBERT}/models/dinov2hand.pth",
           "c6ffaf9fbf57b906a5f288b8dbbbeb8651a5cf7a37623fa284cb8e56bf640d85", 112850895, True),
)


class AssetError(RuntimeError):
    """The extractor files are missing or not the pinned ones."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def check(directory: Path, pins: dict[str, str] | None = None) -> None:
    """Refuse unless every extractor file is present and pinned."""
    pins = C.FEATURE_FILES_SHA256 if pins is None else pins
    expected = {s.name for s in SOURCES}
    if set(pins) != expected:
        raise AssetError("FEATURE_FILES_SHA256 does not pin every extractor file")
    for name in sorted(expected):
        path = directory / name
        if not path.is_file():
            raise AssetError(f"{path} is missing; run `signet validator extractors`")
        if file_sha256(path) != pins[name]:
            raise AssetError(f"{path} is not the pinned file; run `signet validator extractors` "
                             "into an empty directory")


def convert_dinov2(source: Path, dest: Path) -> None:
    from safetensors.torch import save_file

    from signet.common import torch_checkpoint
    from signet.features.dinov2 import from_teacher_checkpoint

    state = from_teacher_checkpoint(torch_checkpoint.load(source))
    save_file(dict(sorted(state.items())), str(dest), metadata={"format": "pt"})


def setup(directory: Path, *, download=None) -> dict[str, str]:
    """Fetch, verify and convert every extractor file; return name -> SHA-256."""
    if download is None:
        from signet.common.http import download
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    # Inside the destination, not the system temp dir: a rename cannot cross
    # filesystems, and in containers /tmp is often a separate mount.
    with tempfile.TemporaryDirectory(prefix=".signet-extractors-", dir=directory) as tmp:
        for source in SOURCES:
            target = directory / source.name
            fetched = Path(tmp) / Path(source.url).name
            log.info("fetching %s", source.url)
            download(source.url, fetched, max_bytes=source.size)
            if file_sha256(fetched) != source.sha256:
                raise AssetError(f"{source.url} is not the file the network pinned")
            if source.convert:
                convert_dinov2(fetched, target)
            else:
                fetched.replace(target)
            written[source.name] = file_sha256(target)
    return written
