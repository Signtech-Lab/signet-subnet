"""Reading a round's weights files: the checks that need the numbers, not the model.

One pass over every model's tensors, before anything runs on the GPU:

* **Layout.** The header must match the architecture's published spec exactly.
  The API checked this at upload; checking again costs a header read.
* **Values.** Every value is checked as the float32 the model runs in: a NaN
  or infinity anywhere (including an F64 value beyond float32's range), a
  magnitude above the round's ``max_abs_weight``, or a subnormal puts the
  model out of the round. The last two exist only to make outputs depend on one GPU's summation
  order or flush-to-zero behaviour.
* **Content hash.** SHA-256 over every tensor's values as little-endian
  float32, in the spec's order. Two files with the same numbers have the same
  content hash whatever their header order, metadata or dtype (bf16, f16 and
  f32 values convert to f32 exactly). Within a round the later of two models
  with the same content hash is out; a model whose content hash equals an
  earlier round's winner's is out too (``signet.evaluation.round``).

Every model's tensors are read in the same fixed order, in fixed-size chunks,
so memory stays bounded by the chunk size times the number of models.

A file sync already verified that cannot be read from this machine's disk is
this machine's problem: the ``OSError`` propagates and the round is abstained
from. Only a file whose bytes are wrong is the miner's.
"""

from __future__ import annotations

import hashlib
import math
import mmap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from signet.common import constants as C
from signet.submission.architecture import ArchitectureSpec, compare
from signet.submission.safetensors import Layout, SafetensorsError, TensorEntry, read_layout

#: Elements read per tensor per model at a time: 2 MiB of float64 per model.
CHUNK_ELEMENTS = 1 << 18

#: How a dtype's bytes become numbers. BF16 is the top half of a float32.
_NUMPY = {"F64": "<f8", "F32": "<f4", "F16": "<f2"}

#: Why a weights file is out before it runs.
SPEC_MISMATCH = "spec_mismatch"
UNREADABLE = "unreadable"
NONFINITE = "nonfinite_weights"
EXTREME = "extreme_weights"

#: Smallest normal float32; a nonzero value below it is subnormal.
_FLOAT32_TINY = float(np.finfo(np.float32).tiny)


def value_problem(values: np.ndarray, *, max_abs: float = C.MAX_ABS_WEIGHT) -> str | None:
    """Why these values (already float32) put a model out, or None."""
    if not np.isfinite(values).all():
        return NONFINITE
    magnitude = np.abs(values)
    if magnitude.size and float(magnitude.max()) > max_abs:
        return EXTREME
    if ((magnitude < _FLOAT32_TINY) & (magnitude != 0)).any():
        return EXTREME
    return None


def _as_float64(buffer, entry: TensorEntry, start: int, count: int) -> np.ndarray:
    """``count`` elements of one tensor from element ``start``, as float64."""
    if entry.dtype == "BF16":
        raw = np.frombuffer(buffer, dtype="<u2", count=count, offset=entry.start + 2 * start)
        return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    if entry.dtype not in _NUMPY:
        raise SafetensorsError(f"{entry.name}: dtype {entry.dtype} is not a float this reads")
    dtype = np.dtype(_NUMPY[entry.dtype])
    raw = np.frombuffer(buffer, dtype=dtype, count=count, offset=entry.start + dtype.itemsize * start)
    return raw.astype(np.float64)


class _Weights:
    """One weights file, mapped. ``data`` is the buffer the header's offsets index."""

    def __init__(self, path: Path, layout: Layout):
        self.layout = layout
        with open(path, "rb") as fh:        # the map keeps its own handle
            self._map = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.data = memoryview(self._map)[8 + layout.header_bytes:]
        self.entries = {t.name: t for t in layout.tensors}

    def chunk(self, name: str, start: int, count: int) -> np.ndarray:
        return _as_float64(self.data, self.entries[name], start, count)

    def close(self) -> None:
        try:
            self.data.release()
            self._map.close()
        except BufferError:      # an array still views the map; it closes when that goes
            pass


@dataclass
class WeightsScan:
    """What one pass over a round's weights found, keyed by hotkey."""

    problems: dict[str, str] = field(default_factory=dict)       # hotkey -> reason it is out
    content_sha256: dict[str, str] = field(default_factory=dict)  # every finite model


def _open_all(models: Mapping[str, Path], spec: ArchitectureSpec, scan: WeightsScan,
              opened: dict[str, _Weights]) -> None:
    """Map every model whose header matches the spec into ``opened``."""
    for hotkey, path in models.items():
        try:
            layout = read_layout(path)
        except SafetensorsError as exc:
            scan.problems[hotkey] = f"{UNREADABLE}: {exc}"
            continue
        if mismatch := compare(layout, spec):
            scan.problems[hotkey] = f"{SPEC_MISMATCH}: {mismatch[0]}"
            continue
        if bad := sorted(t.dtype for t in layout.tensors if t.dtype not in (*_NUMPY, "BF16")):
            scan.problems[hotkey] = f"{UNREADABLE}: dtype {bad[0]}"
            continue
        opened[hotkey] = _Weights(path, layout)


def scan_round(models: Mapping[str, Path], order: Sequence[str], spec: ArchitectureSpec, *,
               chunk_elements: int = CHUNK_ELEMENTS,
               max_abs: float = C.MAX_ABS_WEIGHT) -> WeightsScan:
    """Check every model of one architecture. ``order`` is receipt order, earliest first.

    Every model whose values pass gets its content hash (``content_sha256``).
    ``max_abs`` is the round's ``max_abs_weight`` setting.
    """
    scan = WeightsScan()
    opened: dict[str, _Weights] = {}
    try:
        _open_all(models, spec, scan, opened)
        hotkeys = [h for h in order if h in opened]
        hashers = {h: hashlib.sha256() for h in hotkeys}
        alive = dict.fromkeys(hotkeys, True)
        for name, shape in spec.tensors:
            total = math.prod(shape)
            for start in range(0, total, chunk_elements):
                count = min(chunk_elements, total - start)
                for hotkey in hotkeys:
                    if not alive[hotkey]:
                        continue
                    with np.errstate(over="ignore"):   # F64 beyond float32 -> inf
                        values = opened[hotkey].chunk(name, start, count).astype("<f4")
                    if problem := value_problem(values, max_abs=max_abs):
                        scan.problems[hotkey] = f"{problem}: {name}"
                        alive[hotkey] = False
                        continue
                    hashers[hotkey].update(values.tobytes())
    finally:
        for weights in opened.values():
            weights.close()
    for hotkey in hotkeys:
        if alive[hotkey]:
            scan.content_sha256[hotkey] = hashers[hotkey].hexdigest()
    return scan


def content_sha256(path: Path, spec: ArchitectureSpec, *,
                   chunk_elements: int = CHUNK_ELEMENTS,
                   max_abs: float = C.MAX_ABS_WEIGHT) -> str:
    """One file's content hash, as ``scan_round`` computes it."""
    scan = scan_round({"model": path}, ["model"], spec, chunk_elements=chunk_elements,
                      max_abs=max_abs)
    if "model" not in scan.content_sha256:
        raise ValueError(f"{path}: {scan.problems.get('model', 'unreadable')}")
    return scan.content_sha256["model"]

