"""Fixed architectures: the tensor names and shapes a submission must have.

The network runs a small set of architectures it wrote itself, and a submission
is weights for one of them. The spec is the contract between the two: every
tensor the network's loader expects, with its exact shape. A file with a tensor
missing, an extra tensor, or one shape different is not that architecture, and
is refused before it is ever loaded.

A spec is derived from a real checkpoint (``signet owner spec``) rather
than written by hand, so it cannot disagree with the model it describes. It is
published in this package under ``architectures/<id>.json`` and identified by
the SHA-256 of its canonical form, which the API also publishes: a miner and the
API comparing the same digest are checking against the same contract.

Dtypes are not part of the spec. Which dtypes are accepted is a round setting,
so the owner can allow half precision without minting a new architecture.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from signet.common.hashing import canonical_json
from signet.submission.safetensors import Layout

SPEC_FORMAT = "signet-architecture/1"

#: Where published specs live. Package data, so a pip install carries them.
SPEC_DIR = Path(__file__).resolve().parent / "architectures"

#: Lowercase, digits, dots and dashes: it appears in URLs and file names.
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.-]{2,63}$")

#: How many mismatches a report lists before summarising the rest.
MAX_LISTED = 20


class SpecError(ValueError):
    """A spec document is malformed, or no spec has that id."""


@dataclass(frozen=True)
class ArchitectureSpec:
    id: str
    description: str
    tensors: tuple[tuple[str, tuple[int, ...]], ...]

    @property
    def parameters(self) -> int:
        return sum(math.prod(shape) for _, shape in self.tensors)

    def shapes(self) -> dict[str, tuple[int, ...]]:
        return dict(self.tensors)

    def to_dict(self) -> dict:
        return {
            "format": SPEC_FORMAT,
            "id": self.id,
            "description": self.description,
            "tensors": {name: list(shape) for name, shape in self.tensors},
        }

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict())).hexdigest()

    def summary(self) -> dict:
        return {
            "id": self.id,
            "description": self.description,
            "sha256": self.sha256,
            "tensors": len(self.tensors),
            "parameters": self.parameters,
        }

    @classmethod
    def from_dict(cls, doc: object) -> ArchitectureSpec:
        if not isinstance(doc, dict):
            raise SpecError("a spec must be a JSON object")
        if set(doc) != {"format", "id", "description", "tensors"}:
            raise SpecError("a spec has exactly format, id, description and tensors")
        if doc["format"] != SPEC_FORMAT:
            raise SpecError(f"unsupported spec format {doc['format']!r}")
        spec_id = doc["id"]
        if not isinstance(spec_id, str) or not ID_PATTERN.match(spec_id):
            raise SpecError(f"invalid architecture id {spec_id!r}")
        if not isinstance(doc["description"], str):
            raise SpecError("description must be a string")
        raw = doc["tensors"]
        if not isinstance(raw, dict) or not raw:
            raise SpecError("tensors must be a non-empty object")
        tensors = []
        for name, shape in raw.items():
            if not isinstance(name, str) or not name:
                raise SpecError("a tensor name must be a non-empty string")
            if not isinstance(shape, list) or any(
                isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in shape
            ):
                raise SpecError(f"{name}: shape must be a list of non-negative integers")
            tensors.append((name, tuple(shape)))
        return cls(spec_id, doc["description"], tuple(sorted(tensors)))


def spec_from_layout(spec_id: str, description: str, layout: Layout) -> ArchitectureSpec:
    """The spec a checkpoint defines."""
    if not ID_PATTERN.match(spec_id):
        raise SpecError(f"invalid architecture id {spec_id!r}")
    return ArchitectureSpec(
        spec_id, description, tuple(sorted((t.name, t.shape) for t in layout.tensors))
    )


def load_spec_file(path: str | Path) -> ArchitectureSpec:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SpecError(f"could not read {path}: {exc}") from None
    spec = ArchitectureSpec.from_dict(doc)
    if Path(path).stem != spec.id:
        raise SpecError(f"{Path(path).name} holds the spec for {spec.id!r}")
    return spec


def published_specs(directory: Path | None = None) -> dict[str, ArchitectureSpec]:
    """Every spec this package ships, by id."""
    directory = SPEC_DIR if directory is None else directory
    if not directory.is_dir():
        return {}
    specs = {}
    for path in sorted(directory.glob("*.json")):
        spec = load_spec_file(path)
        specs[spec.id] = spec
    return specs


def write_spec(spec: ArchitectureSpec, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{spec.id}.json"
    # Indented and key-sorted for review in a diff; the digest is over the
    # canonical form, so formatting here does not change it.
    path.write_text(json.dumps(spec.to_dict(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def compare(layout: Layout, spec: ArchitectureSpec) -> list[str]:
    """Every way the file differs from the spec, empty when it matches."""
    expected = spec.shapes()
    actual = layout.shapes()
    problems = []
    for name in sorted(expected.keys() - actual.keys()):
        problems.append(f"missing tensor {name} {list(expected[name])}")
    for name in sorted(actual.keys() - expected.keys()):
        problems.append(f"unexpected tensor {name} {list(actual[name])}")
    for name in sorted(expected.keys() & actual.keys()):
        if expected[name] != actual[name]:
            problems.append(
                f"{name}: shape {list(actual[name])}, the architecture has {list(expected[name])}"
            )
    if len(problems) > MAX_LISTED:
        more = len(problems) - MAX_LISTED
        problems = problems[:MAX_LISTED] + [f"... and {more} more"]
    return problems
