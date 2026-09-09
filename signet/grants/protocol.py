"""The grant protocol: what is committed, what is sealed, and what is checked.

Two payloads and one envelope.

The **request** is what a miner writes on chain, and it is deliberately tiny:
a magic string and the X25519 public key the grant will be sealed to. Nothing
else, because the chain's commitment field holds 128 bytes and the manifest
commitment has to fit in the same slot later.

The **grant** is what comes back, sealed so only the requester can read it. It
names the bucket, the one prefix the credential may write under, and when it
expires. The miner checks all three before using it: a grant for somebody else's
prefix is a bug worth failing on, not a convenience worth accepting.

Sealing is X25519 to the committed key, HKDF-SHA256, then ChaCha20-Poly1305 over
canonical JSON, with the ephemeral public key carried in front. That is NaCl's
sealed box in shape, built here from `pycryptodome`, which arrives with
bittensor: it is not worth a new dependency in the scoring environment to save
thirty lines, and this way a miner needs nothing they do not already have.
"""

from __future__ import annotations

import base64
import json
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime

from Crypto.Cipher import ChaCha20_Poly1305
from Crypto.Hash import SHA256
from Crypto.Protocol.DH import key_agreement
from Crypto.Protocol.KDF import HKDF
from Crypto.PublicKey import ECC

#: Prefix of the on-chain request. Distinct from the manifest commitment's magic
#: so a validator iterating commitments can skip these cheaply and a grant
#: service can skip manifests.
GRANT_MAGIC = "signet-grant/1"

#: Domain separation for the key derivation. A shared secret used for two
#: purposes is one purpose too many.
_KDF_CONTEXT = b"signet-grant/1 x25519-chacha20poly1305"

_REQUEST_RE = re.compile(rf"^{re.escape(GRANT_MAGIC)}\|([A-Za-z0-9_-]{{43}})$")
_PREFIX_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*(/[a-zA-Z0-9._-]+)*/$")

#: Same ceiling the manifest commitment lives under.
MAX_REQUEST_BYTES = 128


class GrantError(ValueError):
    """A request or grant could not be parsed, or did not conform."""


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _canonical(payload: dict) -> bytes:
    """One byte string per document, so a signature or a tag means something."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# The request, written on chain
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GrantRequest:
    """A miner asking for upload access.

    It carries no signature. The chain stores commitments against the hotkey
    that submitted the extrinsic, so reading one from the chain's map already
    tells you who asked; a signature inside would prove the same thing twice and
    cost bytes the 128-byte field does not have.
    """

    public_key: bytes
    """X25519 public key, 32 bytes, that the grant will be sealed to."""

    def __post_init__(self) -> None:
        if not isinstance(self.public_key, bytes) or len(self.public_key) != 32:
            raise GrantError("an X25519 public key is 32 bytes")

    def encode(self) -> str:
        payload = f"{GRANT_MAGIC}|{_b64(self.public_key)}"
        if len(payload.encode()) > MAX_REQUEST_BYTES:
            raise GrantError(
                f"request is {len(payload.encode())} bytes, limit is {MAX_REQUEST_BYTES}"
            )
        return payload

    @staticmethod
    def decode(payload: str) -> GrantRequest:
        """Parse one commitment. Fails cheaply: most commitments are manifests."""
        if not isinstance(payload, str):
            raise GrantError("commitment payload must be a string")
        match = _REQUEST_RE.match(payload.strip())
        if match is None:
            raise GrantError("not a signet grant request")
        key = _unb64(match.group(1))
        if len(key) != 32:
            raise GrantError("request carries a malformed X25519 public key")
        return GrantRequest(public_key=key)


def _import_public(raw: bytes) -> ECC.EccKey:
    """Import a raw 32-byte X25519 public key.

    `ECC.import_key` does not accept the raw form for curve25519, only DER and
    PEM, so the point is constructed directly. X25519 public keys are the
    little-endian u-coordinate, which is what `point_x` wants.
    """
    if len(raw) != 32:
        raise GrantError("an X25519 public key is 32 bytes")
    return ECC.construct(curve="curve25519", point_x=int.from_bytes(raw, "little"))


def new_keypair() -> tuple[bytes, ECC.EccKey]:
    """A fresh X25519 keypair: (public bytes to commit, private key to keep)."""
    private = ECC.generate(curve="curve25519")
    return private.public_key().export_key(format="raw"), private


# ---------------------------------------------------------------------------
# The grant, sealed to the committed key
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Grant:
    """Temporary write access to exactly one prefix of the submission store."""

    hotkey: str
    bucket: str
    prefix: str
    endpoint: str
    access_key_id: str
    secret_access_key: str
    expires_at: str
    session_token: str = ""

    def __post_init__(self) -> None:
        if not _PREFIX_RE.match(self.prefix):
            raise GrantError(
                f"prefix must be a slash-terminated object path, got {self.prefix!r}"
            )
        if not self.endpoint.startswith("https://"):
            raise GrantError("the endpoint must be https")
        for field in ("hotkey", "bucket", "access_key_id", "secret_access_key"):
            if not getattr(self, field):
                raise GrantError(f"{field} must not be empty")
        self.expiry()  # rejects an unparseable timestamp at construction

    def expiry(self) -> datetime:
        try:
            moment = datetime.fromisoformat(self.expires_at)
        except ValueError as exc:
            raise GrantError(f"expires_at is not an ISO-8601 instant: {exc}") from None
        if moment.tzinfo is None:
            raise GrantError("expires_at must carry a UTC offset")
        return moment

    def expired(self, now: datetime | None = None) -> bool:
        return self.expiry() <= (now or datetime.now(UTC))

    def to_dict(self) -> dict:
        return {
            "schema": GRANT_MAGIC,
            "hotkey": self.hotkey,
            "bucket": self.bucket,
            "prefix": self.prefix,
            "endpoint": self.endpoint,
            "access_key_id": self.access_key_id,
            "secret_access_key": self.secret_access_key,
            "session_token": self.session_token,
            "expires_at": self.expires_at,
        }

    @staticmethod
    def from_dict(payload: dict) -> Grant:
        if payload.get("schema") != GRANT_MAGIC:
            raise GrantError(f"not a {GRANT_MAGIC} grant")
        try:
            return Grant(
                hotkey=payload["hotkey"],
                bucket=payload["bucket"],
                prefix=payload["prefix"],
                endpoint=payload["endpoint"],
                access_key_id=payload["access_key_id"],
                secret_access_key=payload["secret_access_key"],
                session_token=payload.get("session_token", ""),
                expires_at=payload["expires_at"],
            )
        except KeyError as exc:
            raise GrantError(f"grant is missing {exc.args[0]}") from None


def seal_grant(grant: Grant, recipient_public_key: bytes) -> bytes:
    """Seal a grant to the key the miner committed.

    Anonymous: the sender is a fresh ephemeral key, so the ciphertext says
    nothing about who wrote it, and the mailbox it lands in needs no access
    control. Only the holder of the committed secret can open it.
    """
    recipient = _import_public(recipient_public_key)
    ephemeral = ECC.generate(curve="curve25519")
    ephemeral_public = ephemeral.public_key().export_key(format="raw")

    key = key_agreement(
        static_priv=ephemeral,
        static_pub=recipient,
        kdf=lambda secret: HKDF(
            secret, 32, ephemeral_public + recipient_public_key, SHA256,
            context=_KDF_CONTEXT,
        ),
    )
    nonce = secrets.token_bytes(12)
    cipher = ChaCha20_Poly1305.new(key=key, nonce=nonce)
    cipher.update(ephemeral_public)
    ciphertext, tag = cipher.encrypt_and_digest(_canonical(grant.to_dict()))
    return ephemeral_public + nonce + tag + ciphertext


def open_grant(sealed: bytes, private_key: ECC.EccKey) -> Grant:
    """Open a sealed grant. Raises rather than returning anything on failure."""
    if len(sealed) < 32 + 12 + 16:
        raise GrantError("sealed grant is too short to contain its own header")
    ephemeral_public, nonce, tag = sealed[:32], sealed[32:44], sealed[44:60]
    ciphertext = sealed[60:]
    recipient_public = private_key.public_key().export_key(format="raw")

    key = key_agreement(
        static_priv=private_key,
        static_pub=_import_public(ephemeral_public),
        kdf=lambda secret: HKDF(
            secret, 32, ephemeral_public + recipient_public, SHA256,
            context=_KDF_CONTEXT,
        ),
    )
    cipher = ChaCha20_Poly1305.new(key=key, nonce=nonce)
    cipher.update(ephemeral_public)
    try:
        plaintext = cipher.decrypt_and_verify(ciphertext, tag)
    except ValueError as exc:
        raise GrantError(f"sealed grant did not authenticate: {exc}") from None
    return Grant.from_dict(json.loads(plaintext))
