"""Reading and validating a safetensors header without loading any tensor.

A safetensors file is an 8-byte little-endian header length, a JSON header, and
one flat byte buffer the header indexes into. Everything a validator needs to
know before trusting the file (which tensors, what shapes and dtypes, whether
the offsets tile the buffer exactly) is in the header, so this reads only that.
The API server reads the same bytes with two ranged GETs and never downloads a
multi-gigabyte object just to discover it is malformed.

The checks are deliberately stricter than the reference loader's, because the
file is adversarial input to a server rather than a model a user chose to open:

* the header must be valid UTF-8 JSON with no duplicate keys and no NaN or
  Infinity constants (``json`` accepts both by default; a duplicate key is the
  classic way to make two parsers disagree about the same bytes);
* every tensor entry has exactly ``dtype``, ``shape`` and ``data_offsets``;
* the offsets tile the data buffer with no gap, overlap or trailing byte, so
  there is nowhere to hide bytes the tensors do not account for.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

#: Bytes per element for every dtype the safetensors format defines.
DTYPE_SIZES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E5M2": 1, "F8_E4M3": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

#: Floating-point dtypes a settings document may allow: the ones validators read
#: (signet.evaluation.weights). The FP8 dtypes are left out on purpose: a file in
#: them would pass upload and then be unreadable to every validator.
FLOAT_DTYPES = frozenset({"F64", "F32", "F16", "BF16"})

#: Ceiling on the header. The launch architecture's header is about 60 KB (468
#: tensors); 1 MiB leaves room for any architecture of this size and keeps a
#: hostile header from costing the API gigabytes of memory to parse (the JSON
#: of a 100 MB header takes ~2.5 GB and ~20 s). Applied before anything is read.
MAX_HEADER_BYTES = 1 << 20

#: Ceiling on ``__metadata__``, as serialised JSON. Trainers write a key or two;
#: anything larger is content the API would store and serve to validators.
MAX_METADATA_BYTES = 4096

#: Size of the little-endian u64 that precedes the header.
PREFIX_BYTES = 8

METADATA_KEY = "__metadata__"


class SafetensorsError(ValueError):
    """The bytes are not a well-formed safetensors file."""


@dataclass(frozen=True)
class TensorEntry:
    name: str
    dtype: str
    shape: tuple[int, ...]
    start: int
    end: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class Layout:
    """What a header says the file contains."""

    file_size: int
    header_bytes: int
    header_sha256: str
    tensors: tuple[TensorEntry, ...]
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def parameters(self) -> int:
        return sum(t.numel for t in self.tensors)

    @property
    def dtypes(self) -> frozenset[str]:
        return frozenset(t.dtype for t in self.tensors)

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {t.name: t.shape for t in self.tensors}


def header_length(prefix: bytes, file_size: int) -> int:
    """Decode and bound the 8-byte prefix."""
    if file_size < PREFIX_BYTES + 2:
        raise SafetensorsError(f"file is {file_size} bytes, too small to hold a header")
    if len(prefix) < PREFIX_BYTES:
        raise SafetensorsError("could not read the 8-byte header length")
    (length,) = struct.unpack("<Q", prefix[:PREFIX_BYTES])
    if length < 2:
        raise SafetensorsError(f"header length {length} cannot hold a JSON object")
    if length > MAX_HEADER_BYTES:
        raise SafetensorsError(f"header length {length} exceeds {MAX_HEADER_BYTES} bytes")
    if PREFIX_BYTES + length > file_size:
        raise SafetensorsError(
            f"header length {length} runs past the end of a {file_size}-byte file"
        )
    return int(length)


def _no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in pairs:
        if key in out:
            raise SafetensorsError(f"header repeats the key {key!r}")
        out[key] = value
    return out


def _no_lone_surrogates(value: object) -> None:
    """Refuse a string that is not Unicode text (``"\\ud800"`` decodes to a lone
    surrogate). Python's ``json`` accepts one; the reference loader does not,
    so such a file would pass here and then fail to load on every validator."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            raise SafetensorsError("header holds a string that is not valid Unicode") from None
    elif isinstance(value, dict):
        for key, item in value.items():
            _no_lone_surrogates(key)
            _no_lone_surrogates(item)
    elif isinstance(value, list):
        for item in value:
            _no_lone_surrogates(item)


def _no_constants(token: str) -> object:
    raise SafetensorsError(f"header contains the non-JSON constant {token}")


def _shape(name: str, raw: object) -> tuple[int, ...]:
    if not isinstance(raw, list):
        raise SafetensorsError(f"{name}: shape is not a list")
    dims = []
    for dim in raw:
        # bool is an int subclass; True must not pass as a dimension of 1.
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise SafetensorsError(f"{name}: shape holds {dim!r}, not a non-negative integer")
        dims.append(dim)
    return tuple(dims)


def parse_layout(prefix: bytes, header: bytes, file_size: int) -> Layout:
    """Validate a header read from a file of ``file_size`` bytes.

    ``header`` is exactly the ``header_length`` bytes after the prefix.
    """
    length = header_length(prefix, file_size)
    if len(header) != length:
        raise SafetensorsError(f"read {len(header)} header bytes, expected {length}")
    try:
        text = header.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SafetensorsError(f"header is not UTF-8: {exc}") from None
    if not text.startswith("{"):
        raise SafetensorsError("header does not start with '{'")
    try:
        doc = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
    except json.JSONDecodeError as exc:
        raise SafetensorsError(f"header is not valid JSON: {exc.msg} at {exc.pos}") from None
    except SafetensorsError:
        raise
    except (ValueError, RecursionError, MemoryError) as exc:
        # An integer of thousands of digits (ValueError) or deep nesting
        # (RecursionError) is hostile input, not a crash of the checker: it
        # must end as a rejection like any other bad header.
        raise SafetensorsError(f"header is not acceptable JSON: {type(exc).__name__}") from None
    if not isinstance(doc, dict):
        raise SafetensorsError("header is not a JSON object")
    _no_lone_surrogates(doc)

    metadata: dict[str, str] = {}
    raw_meta = doc.pop(METADATA_KEY, None)
    if raw_meta is not None:
        if not isinstance(raw_meta, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
        ):
            raise SafetensorsError("__metadata__ must map strings to strings")
        if len(json.dumps(raw_meta)) > MAX_METADATA_BYTES:
            raise SafetensorsError(f"__metadata__ is larger than {MAX_METADATA_BYTES} bytes")
        metadata = dict(raw_meta)

    tensors: list[TensorEntry] = []
    for name, entry in doc.items():
        if not name:
            raise SafetensorsError("a tensor has an empty name")
        if not isinstance(entry, dict) or set(entry) != {"dtype", "shape", "data_offsets"}:
            raise SafetensorsError(
                f"{name}: an entry must have exactly dtype, shape and data_offsets"
            )
        dtype = entry["dtype"]
        if not isinstance(dtype, str) or dtype not in DTYPE_SIZES:
            raise SafetensorsError(f"{name}: unknown dtype {dtype!r}")
        shape = _shape(name, entry["shape"])
        offsets = entry["data_offsets"]
        if (
            not isinstance(offsets, list) or len(offsets) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) for o in offsets)
        ):
            raise SafetensorsError(f"{name}: data_offsets must be two integers")
        start, end = offsets
        if not 0 <= start <= end:
            raise SafetensorsError(f"{name}: data_offsets [{start}, {end}] are out of order")
        expected = math.prod(shape) * DTYPE_SIZES[dtype]
        if end - start != expected:
            raise SafetensorsError(
                f"{name}: {dtype}{list(shape)} needs {expected} bytes, offsets span {end - start}"
            )
        tensors.append(TensorEntry(name, dtype, shape, start, end))

    data_bytes = file_size - PREFIX_BYTES - length
    cursor = 0
    for tensor in sorted(tensors, key=lambda t: (t.start, t.end)):
        if tensor.start != cursor:
            kind = "gap" if tensor.start > cursor else "overlap"
            raise SafetensorsError(f"{tensor.name}: {kind} in the data buffer at byte {cursor}")
        cursor = tensor.end
    if cursor != data_bytes:
        raise SafetensorsError(
            f"tensors cover {cursor} bytes of a {data_bytes}-byte data buffer"
        )

    return Layout(
        file_size=file_size,
        header_bytes=length,
        header_sha256=hashlib.sha256(header).hexdigest(),
        tensors=tuple(sorted(tensors, key=lambda t: t.name)),
        metadata=metadata,
    )


def read_layout(path: str | Path) -> Layout:
    """Validate the header of a file on disk."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as fh:
        prefix = fh.read(PREFIX_BYTES)
        length = header_length(prefix, size)
        header = fh.read(length)
    return parse_layout(prefix, header, size)
