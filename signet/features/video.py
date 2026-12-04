"""Decoding a clip into RGB frames at the architecture's frame rate.

FFmpeg through PyAV, software decoding. A frame is kept when it is the first
at or after the next target time k / FPS (times relative to the first frame),
so 30 fps video keeps every second frame and 24 fps a fixed pattern; slower
video keeps every frame. Stops after MAX_FRAMES.
"""

from __future__ import annotations

from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import numpy as np

from signet.model.config import FPS, MAX_FRAMES


class VideoError(ValueError):
    """A clip that cannot be decoded."""


def frames(path: Path, *, fps: int = FPS, max_frames: int = MAX_FRAMES) -> Iterator[np.ndarray]:
    """RGB frames (height, width, 3), uint8, at ``fps``."""
    import av

    try:
        container = av.open(str(path))
    except (av.error.FFmpegError, OSError) as exc:
        raise VideoError(f"{path}: {exc}") from None
    with container:
        if not container.streams.video:
            raise VideoError(f"{path}: no video stream")
        stream = container.streams.video[0]
        rate = stream.average_rate or Fraction(30)
        start: Fraction | None = None
        target, kept, index = 0, 0, -1
        try:
            for frame in container.decode(stream):
                index += 1
                if frame.pts is not None and stream.time_base is not None:
                    when = Fraction(frame.pts) * stream.time_base
                else:
                    when = Fraction(index) / rate
                start = when if start is None else start
                elapsed = (when - start) * fps          # in target frames
                if elapsed + Fraction(1, 1000) < target:
                    continue
                yield frame.to_ndarray(format="rgb24")
                kept += 1
                if kept >= max_frames:
                    return
                while target <= elapsed:
                    target += 1
        except av.error.FFmpegError as exc:
            raise VideoError(f"{path}: {exc}") from None
    if kept == 0:
        raise VideoError(f"{path}: no frames")
