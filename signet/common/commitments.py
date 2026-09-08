"""On-chain commitment payloads.

A miner's entire on-chain footprint is one string that says: "the manifest with
this content digest, published at this location, is my submission." The chain
stores the digest; the manifest bytes themselves live off-chain at a location
the payload points to.

The chain's commitment field is small, so the payload is compact: the digest
travels as unpadded base64url (43 characters) rather than hex (64), which leaves
useful room for the pointer.

Payload grammar::

    signet1|<digest_b64url>|<uri>

Example::

    signet1|3q2-7wAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA|hf:alice/signet-model/manifest.json

The manifest is fetched from ``uri``, its canonical digest recomputed, and
compared against the committed digest. A mismatch means the miner moved the
document after committing, and the submission is rejected — which is the whole
point of committing a digest rather than a URL.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass

from signet.common.constants import COMMITMENT_MAGIC

#: Field separator. Cannot occur in base64url and is not valid in the URI forms
#: accepted below.
SEPARATOR = "|"

#: Hard ceiling on the encoded payload. The chain's commitment field holds 128
#: bytes; staying under it is the submitter's responsibility.
MAX_PAYLOAD_BYTES = 128

_B64_DIGEST_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

#: Accepted pointer forms. Each resolves to immutable content:
#:   hf:<owner>/<repo>/<path>@<revision>   Hugging Face at a pinned revision
#:   r2:<bucket>/<key>                     content-addressed object storage
#:   https://...                           any URL; the digest is what binds it
_URI_RE = re.compile(r"^(hf:[^|]+|r2:[^|]+|https://[^|]+)$")


class CommitmentError(ValueError):
    """A commitment payload could not be parsed or did not conform."""


def _b64_encode(hex_digest: str) -> str:
    return base64.urlsafe_b64encode(bytes.fromhex(hex_digest)).decode().rstrip("=")


def _b64_decode(b64_digest: str) -> str:
    padding = "=" * (-len(b64_digest) % 4)
    return base64.urlsafe_b64decode(b64_digest + padding).hex()


@dataclass(frozen=True)
class Commitment:
    """A parsed on-chain commitment."""

    digest: str
    """Manifest digest, lowercase hex."""

    uri: str
    """Where the manifest bytes can be fetched."""

    def encode(self) -> str:
        """Render the payload written to chain."""
        if not _HEX_DIGEST_RE.match(self.digest):
            raise CommitmentError(f"digest must be 64 lowercase hex chars: {self.digest!r}")
        if not _URI_RE.match(self.uri):
            raise CommitmentError(f"unsupported uri form: {self.uri!r}")

        payload = SEPARATOR.join([COMMITMENT_MAGIC, _b64_encode(self.digest), self.uri])
        encoded = payload.encode("utf-8")
        if len(encoded) > MAX_PAYLOAD_BYTES:
            raise CommitmentError(
                f"payload is {len(encoded)} bytes, limit is {MAX_PAYLOAD_BYTES}; "
                "shorten the uri"
            )
        return payload

    @staticmethod
    def decode(payload: str) -> Commitment:
        """Parse a payload read from chain.

        Raises ``CommitmentError`` for anything that is not ours or not
        well-formed. Callers iterate every commitment on the subnet, most of
        which may be from an older spec version, so this must fail cheaply and
        without side effects.
        """
        if not isinstance(payload, str):
            raise CommitmentError(f"payload must be str, got {type(payload).__name__}")

        parts = payload.strip().split(SEPARATOR)
        if len(parts) != 3:
            raise CommitmentError(f"expected 3 fields, got {len(parts)}")

        magic, digest_b64, uri = parts
        if magic != COMMITMENT_MAGIC:
            raise CommitmentError(f"not a {COMMITMENT_MAGIC} payload: {magic!r}")
        if not _B64_DIGEST_RE.match(digest_b64):
            raise CommitmentError(f"malformed digest field: {digest_b64!r}")
        if not _URI_RE.match(uri):
            raise CommitmentError(f"unsupported uri form: {uri!r}")

        try:
            digest = _b64_decode(digest_b64)
        except (ValueError, base64.binascii.Error) as exc:  # type: ignore[attr-defined]
            raise CommitmentError(f"digest is not valid base64url: {exc}") from exc

        return Commitment(digest=digest, uri=uri)


def is_ours(payload: str) -> bool:
    """Cheap pre-filter before a full parse."""
    return isinstance(payload, str) and payload.startswith(COMMITMENT_MAGIC + SEPARATOR)
