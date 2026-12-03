"""The evaluation-data bundle a validator receives, and how it is checked.

The owner prepares each round's evaluation clips and keeps them private.
Validators receive them after submissions close, as one bundle, and never
publish them. This module is what makes the bundle trustworthy without trusting
the channel it came through:

**Manifest.** The round's clips, in order, with their size, sha256, duration and
English, plus a salt. ``manifest.json`` is the first member of the bundle, as
canonical JSON bytes.

**Commitment.** ``sha256:`` + sha256 of those bytes. The API publishes it in
``/rounds/current`` before the round takes any upload, so the selection is
fixed before any model exists. The salt stops anyone from testing a guess
against it. A validator that saw the commitment during the round
refuses a bundle that does not hash to it.

**Bundle.** One uncompressed tar: ``manifest.json`` then ``clips/0000.mp4``,
``clips/0001.mp4`` and so on, in manifest order. Anything else is refused: a
member missing, extra, renamed, out of order or not a regular file, or a clip
whose size or sha256 differs from the manifest.

**Release record.** What the API hands a validator with the download link,
signed by the API's hotkey: round, number of clips, commitment, when it was
recorded, and the bundle's sha256 and size.

Light by design (standard library and ``signet.common`` only), like the rest of
what a validator needs before it runs a model.
"""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

from signet.common.hashing import canonical_json

MANIFEST_FORMAT = "signet-eval-manifest/1"
RELEASE_FORMAT = "signet-eval-release/1"
MANIFEST_MEMBER = "manifest.json"

PREFIX = "/api/v1"

#: A manifest is a few KB; this bounds what a reader holds in memory before the
#: commitment has been checked.
MAX_MANIFEST_BYTES = 4 << 20

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_TAGGED = re.compile(r"^sha256:[0-9a-f]{64}$")
_READ_CHUNK = 8 << 20


class EvalFormatError(ValueError):
    """A manifest, bundle or release record that is not exactly what it should be."""


# --------------------------------------------------------------------- paths


def path_validator_submissions(round_id: int) -> str:
    return f"{PREFIX}/validator/rounds/{round_id}/submissions"


def path_validator_bundle(round_id: int) -> str:
    return f"{PREFIX}/validator/rounds/{round_id}/eval-bundle"


def clip_member(index: int) -> str:
    return f"clips/{index:04d}.mp4"


# --------------------------------------------------------------------- hashing


def tagged(digest_hex: str) -> str:
    return f"sha256:{digest_hex}"


def is_tagged_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_TAGGED.match(value))


def is_hex_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def check_clip_fields(label, size, sha, reference) -> None:
    """A clip's size, sha256 and English; ``label`` names it in an error."""
    if not isinstance(reference, str) or not reference.strip():
        raise EvalFormatError(f"{label}: reference must be a non-empty string")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise EvalFormatError(f"{label}: bytes must be a positive integer")
    if not is_hex_sha256(sha):
        raise EvalFormatError(f"{label}: sha256 must be 64 lowercase hex digits")


# --------------------------------------------------------------------- manifest


@dataclass(frozen=True)
class ManifestClip:
    index: int
    bytes: int
    sha256: str
    duration_s: float
    reference: str

    @property
    def member(self) -> str:
        return clip_member(self.index)

    def to_dict(self) -> dict:
        return {"index": self.index, "member": self.member, "bytes": self.bytes,
                "sha256": self.sha256, "duration_s": self.duration_s,
                "reference": self.reference}


@dataclass(frozen=True)
class Manifest:
    round_id: int
    salt: str
    clips: tuple[ManifestClip, ...]

    @property
    def clip_count(self) -> int:
        return len(self.clips)

    def to_dict(self) -> dict:
        return {"format": MANIFEST_FORMAT, "round_id": self.round_id, "salt": self.salt,
                "clips": [c.to_dict() for c in self.clips]}

    def canonical(self) -> bytes:
        return canonical_json(self.to_dict())

    def commitment(self) -> str:
        return tagged(hashlib.sha256(self.canonical()).hexdigest())

    @classmethod
    def from_dict(cls, doc: object) -> Manifest:
        if not isinstance(doc, dict):
            raise EvalFormatError("the manifest must be an object")
        expected = {"format", "round_id", "salt", "clips"}
        if set(doc) != expected:
            raise EvalFormatError(f"manifest keys must be exactly {sorted(expected)}")
        if doc["format"] != MANIFEST_FORMAT:
            raise EvalFormatError(f"manifest format must be {MANIFEST_FORMAT!r}")
        round_id = doc["round_id"]
        if not isinstance(round_id, int) or isinstance(round_id, bool) or round_id < 1:
            raise EvalFormatError("round_id must be a positive integer")
        if not is_hex_sha256(doc["salt"]):
            raise EvalFormatError("salt must be 64 lowercase hex digits")
        raw_clips = doc["clips"]
        if not isinstance(raw_clips, list) or not raw_clips:
            raise EvalFormatError("clips must be a non-empty list")
        keys = {"index", "member", "bytes", "sha256", "duration_s", "reference"}
        clips = []
        for i, raw in enumerate(raw_clips):
            if not isinstance(raw, dict) or set(raw) != keys:
                raise EvalFormatError(f"clip {i}: keys must be exactly {sorted(keys)}")
            if raw["index"] != i or raw["member"] != clip_member(i):
                raise EvalFormatError(f"clip {i}: index and member must be {i}, {clip_member(i)}")
            check_clip_fields(f"clip {i}", raw["bytes"], raw["sha256"], raw["reference"])
            duration = raw["duration_s"]
            if not isinstance(duration, (int, float)) or isinstance(duration, bool):
                raise EvalFormatError(f"clip {i}: duration_s must be a number")
            clips.append(ManifestClip(i, raw["bytes"], raw["sha256"], duration, raw["reference"]))
        if len({c.sha256 for c in clips}) != len(clips):
            raise EvalFormatError("a clip appears twice in the manifest")
        return cls(round_id, doc["salt"], tuple(clips))


# --------------------------------------------------------------------- bundle


@dataclass(frozen=True)
class BundleCheck:
    manifest: Manifest
    sha256: str          # of the whole bundle, hex
    bytes: int


class _HashingReader:
    """Hashes and counts every byte read through it."""

    def __init__(self, raw):
        self._raw = raw
        self.digest = hashlib.sha256()
        self.count = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self._raw.read() if size is None or size < 0 else self._raw.read(size)
        self.digest.update(chunk)
        self.count += len(chunk)
        return chunk


def verify_bundle_stream(fileobj, *, commitment: str, round_id: int | None = None,
                         clip_count: int | None = None) -> BundleCheck:
    """Check a bundle read once, front to back, from ``fileobj``.

    Nothing is written to disk. The whole stream is read, so the returned
    sha256 and size cover every byte, padding included.
    """
    reader = _HashingReader(fileobj)
    manifest: Manifest | None = None
    seen = 0
    try:
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                if manifest is None:
                    manifest = _read_manifest(tar, member, commitment)
                    for name, want, got in (("round", round_id, manifest.round_id),
                                            ("clip count", clip_count, manifest.clip_count)):
                        if want is not None and want != got:
                            raise EvalFormatError(f"the bundle's {name} is {got!r}, "
                                                  f"expected {want!r}")
                    continue
                if seen >= manifest.clip_count:
                    raise EvalFormatError(f"unexpected member {member.name!r} after the last clip")
                clip = manifest.clips[seen]
                if member.name != clip.member:
                    raise EvalFormatError(f"member {seen + 1} is {member.name!r}, "
                                          f"expected {clip.member!r}")
                if not member.isreg() or member.size != clip.bytes:
                    raise EvalFormatError(f"{member.name} is not the {clip.bytes}-byte file "
                                          "the manifest names")
                digest = hashlib.sha256()
                fh = tar.extractfile(member)
                while chunk := fh.read(_READ_CHUNK):
                    digest.update(chunk)
                if digest.hexdigest() != clip.sha256:
                    raise EvalFormatError(f"{member.name} does not match its sha256")
                seen += 1
    except tarfile.TarError as exc:
        raise EvalFormatError(f"not a readable tar: {exc}") from None
    if manifest is None:
        raise EvalFormatError(f"the bundle must start with {MANIFEST_MEMBER}")
    if seen != manifest.clip_count:
        raise EvalFormatError(f"the bundle holds {seen} of {manifest.clip_count} clips")
    while reader.read(_READ_CHUNK):
        pass
    return BundleCheck(manifest, reader.digest.hexdigest(), reader.count)


def _read_manifest(tar: tarfile.TarFile, member: tarfile.TarInfo, commitment: str) -> Manifest:
    if member.name != MANIFEST_MEMBER or not member.isreg():
        raise EvalFormatError(f"the bundle must start with {MANIFEST_MEMBER}")
    if member.size > MAX_MANIFEST_BYTES:
        raise EvalFormatError(f"{MANIFEST_MEMBER} is {member.size} bytes; "
                              f"at most {MAX_MANIFEST_BYTES}")
    raw = tar.extractfile(member).read()
    if tagged(hashlib.sha256(raw).hexdigest()) != commitment:
        raise EvalFormatError("the manifest does not match the round's commitment")
    try:
        return Manifest.from_dict(json.loads(raw))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvalFormatError(f"the manifest is not JSON: {exc}") from None


def verify_bundle(path: Path, *, commitment: str, round_id: int | None = None,
                  clip_count: int | None = None, bundle_sha256: str | None = None) -> Manifest:
    """Check a bundle file completely and return its manifest.

    ``bundle_sha256`` is the hex digest the release record names; given, the
    file must hash to it as well.
    """
    try:
        with open(path, "rb") as fh:
            check = verify_bundle_stream(fh, commitment=commitment, round_id=round_id,
                                         clip_count=clip_count)
    except OSError as exc:
        raise EvalFormatError(f"cannot read {path}: {exc}") from None
    if bundle_sha256 is not None and check.sha256 != bundle_sha256:
        raise EvalFormatError("the bundle does not match the sha256 it was released with")
    return check.manifest


def read_bundle_clip(path: Path, member: str) -> bytes:
    """One clip's bytes from a verified bundle."""
    with tarfile.open(path, "r:") as tar:
        return tar.extractfile(tar.getmember(member)).read()


def unpack(path: Path, manifest: Manifest, dest: Path) -> Path:
    """Write a verified bundle's clips to ``dest/clips/<index>.mp4``, and its manifest.

    Files are named from the manifest, never from the tar, so nothing in the
    archive chooses where a byte is written. Each clip is hashed again as it is
    written. Returns ``dest``.
    """
    clips_dir = dest / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    (dest / MANIFEST_MEMBER).write_bytes(manifest.canonical())
    with tarfile.open(path, "r:") as tar:
        for clip in manifest.clips:
            target = clips_dir / f"{clip.index:04d}.mp4"
            digest = hashlib.sha256()
            source = tar.extractfile(tar.getmember(clip.member))
            with open(target, "wb") as out:
                while chunk := source.read(_READ_CHUNK):
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != clip.sha256:
                raise EvalFormatError(f"{clip.member} changed after it was verified")
    return dest


# --------------------------------------------------------------------- release


def release_message(record: dict) -> bytes:
    """The exact bytes a release record's signature covers."""
    if not isinstance(record, dict) or record.get("format") != RELEASE_FORMAT:
        raise EvalFormatError(f"release record format must be {RELEASE_FORMAT!r}")
    return canonical_json(record)


def verify_release(record: dict, signature: str, signer_ss58: str) -> bool:
    """Whether ``signature`` is ``signer_ss58``'s signature over ``record``."""
    from signet.common.chain import verify_signature

    try:
        message = release_message(record)
    except EvalFormatError:
        return False
    if not isinstance(signature, str) or not signature.startswith("0x"):
        return False
    try:
        return verify_signature(signer_ss58, message, bytes.fromhex(signature[2:]))
    except ValueError:
        return False


def check_release(record: object) -> dict:
    """The release record's fields, checked for shape. Returns the record."""
    keys = {"format", "round_id", "clip_count", "commitment", "committed_at", "bundle_sha256",
            "bundle_bytes", "released_at"}
    if not isinstance(record, dict) or set(record) != keys:
        raise EvalFormatError(f"a release record has exactly {sorted(keys)}")
    if record["format"] != RELEASE_FORMAT:
        raise EvalFormatError(f"release record format must be {RELEASE_FORMAT!r}")
    for name in ("round_id", "clip_count", "bundle_bytes"):
        value = record[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise EvalFormatError(f"{name} must be a positive integer")
    if not is_tagged_sha256(record["commitment"]):
        raise EvalFormatError("commitment must be sha256:<64 hex>")
    if not is_hex_sha256(record["bundle_sha256"]):
        raise EvalFormatError("bundle_sha256 must be 64 hex digits")
    return record
