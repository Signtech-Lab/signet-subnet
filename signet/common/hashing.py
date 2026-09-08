"""Content hashing.

Two things get hashed in this subnet and they are hashed differently on purpose.

**Weight files** are hashed byte-for-byte with SHA-256, streamed, because the
validator must confirm the artifact it downloaded is the artifact the miner
committed to — and because a multi-gigabyte safetensors file cannot be held in
memory to do it.

**The manifest** is hashed over a canonical JSON serialisation, because the
miner and the validator will serialise the same document independently and must
arrive at the same digest. Key order, whitespace and unicode escaping all have
to be pinned or two honest parties disagree about a document neither of them
altered.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

#: Read size for streamed file hashing. Large enough that syscall overhead is
#: irrelevant on multi-gigabyte weights, small enough to stay off the heap.
_CHUNK_BYTES = 1024 * 1024


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes, lowercase hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Serialise deterministically.

    ``sort_keys`` fixes ordering, the separators drop insignificant whitespace,
    and ``ensure_ascii`` escapes non-ASCII so the byte sequence does not depend
    on the writer's encoding choices.
    """
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


def manifest_digest(manifest: Any) -> str:
    """SHA-256 over a manifest's canonical serialisation, lowercase hex.

    Accepts either a ``Manifest`` or the plain dict it parses from, so a miner
    can compute the digest before constructing the typed object and a validator
    can recompute it from what it actually received.
    """
    obj = manifest.to_dict() if hasattr(manifest, "to_dict") else manifest
    return hashlib.sha256(canonical_json(obj)).hexdigest()


def verify_files(
    declared: dict[str, str], root: str | Path
) -> tuple[bool, list[str]]:
    """Recompute every declared file's digest against what is on disk.

    Returns ``(ok, problems)``. Every declared file must be present and match;
    undeclared files under ``root`` are ignored, since a repository may legitimately
    carry a README or a tokenizer the manifest does not pin.
    """
    root = Path(root)
    problems: list[str] = []
    for name, expected in sorted(declared.items()):
        path = root / name
        if not path.is_file():
            problems.append(f"{name}: declared but not present")
            continue
        actual = sha256_file(path)
        if actual != expected:
            problems.append(f"{name}: sha256 {actual} != declared {expected}")
    return (not problems), problems
