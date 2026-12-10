"""The submission API's wire format, shared by the API server and the miner CLI.

Requests that act for a hotkey are signed with ``btauth/1``
(``bittensor.http_auth``): the miner's hotkey signs the method, the exact path,
the SHA-256 of the body, a nanosecond nonce and the API's own hotkey as the
receiver. The API therefore learns *which hotkey* is asking without a session,
a password or an on-chain write, and a captured request cannot be replayed or
redirected to another service. Signed endpoints take no query string, so the
signed path is exactly the route.

Bodies are canonical JSON (sorted keys, no whitespace) so that the bytes the
client hashed are the bytes the server hashes.

Every outcome the API reaches is recorded in a **receipt** signed by the API's
hotkey, which a miner can verify offline and show to anyone.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from signet.common.hashing import canonical_json
from signet.submission.payment import PaymentError, PaymentRef

API_VERSION = 1
PREFIX = "/api/v1"

PATH_INFO = f"{PREFIX}/info"
PATH_SETTINGS = f"{PREFIX}/settings"
PATH_SETTINGS_HISTORY = f"{PREFIX}/settings/history"
PATH_ARCHITECTURES = f"{PREFIX}/architectures"
PATH_ROUND_CURRENT = f"{PREFIX}/rounds/current"
PATH_ELIGIBILITY = f"{PREFIX}/me/eligibility"
PATH_UPLOADS = f"{PREFIX}/uploads"
PATH_UPLOADS_COMPLETE = f"{PREFIX}/uploads/complete"
PATH_ADMIN_SETTINGS = f"{PREFIX}/admin/settings"


def path_round_settings(round_id: int) -> str:
    """GET: the settings version a round is judged by (public, like every version)."""
    return f"{PATH_SETTINGS}/rounds/{int(round_id)}"


def path_architecture(arch_id: str) -> str:
    return f"{PATH_ARCHITECTURES}/{arch_id}"


def path_my_submission(round_id: int) -> str:
    return f"{PREFIX}/me/submissions/{int(round_id)}"


#: Published round results, and each round winner's weights file.
PATH_RESULTS_ROUNDS = "/api/rounds"


def path_winner_model(round_id: int) -> str:
    return f"{PATH_RESULTS_ROUNDS}/{int(round_id)}/winner-model"


def path_round_submissions(round_id: int) -> str:
    return f"{PREFIX}/rounds/{int(round_id)}/submissions"


#: The one file a submission consists of.
WEIGHTS_FILENAME = "model.safetensors"


def upload_key(round_id: int, hotkey: str) -> str:
    """Where the miner's credential lets them write: this key and nothing else."""
    return f"uploads/{int(round_id):06d}/{hotkey}/{WEIGHTS_FILENAME}"


def frozen_key(round_id: int, hotkey: str) -> str:
    """Where the API copies a completed upload. No miner credential reaches it,
    so the bytes checked are the bytes evaluated."""
    return f"frozen/{int(round_id):06d}/{hotkey}/{WEIGHTS_FILENAME}"


# Submission states. A slot is (round, hotkey); it exists from the moment upload
# access is granted, and each hotkey gets one per round.
GRANTED = "granted"      # paid and granted; waiting for the upload to be completed
UPLOADED = "uploaded"    # completion accepted; the API is checking the bytes
ACCEPTED = "accepted"    # checked; this is the hotkey's entry for the round
REJECTED = "rejected"    # checked and refused; ``reason`` says why
EXPIRED = "expired"      # the round closed before the upload was completed
STATES = (GRANTED, UPLOADED, ACCEPTED, REJECTED, EXPIRED)
FINAL_STATES = frozenset({ACCEPTED, REJECTED, EXPIRED})

# Why a completed upload was rejected. Final: a fee is never refunded, and the
# slot is used.
R_HASH_MISMATCH = "hash_mismatch"
R_SIZE_MISMATCH = "size_mismatch"
R_BAD_HEADER = "bad_header"
R_ARCHITECTURE = "architecture_mismatch"
R_DTYPE = "dtype_not_allowed"
R_TOO_LARGE = "too_large"
R_TOO_MANY_PARAMETERS = "too_many_parameters"
R_DUPLICATE = "duplicate"
R_NOT_COMPLETED = "not_completed"
R_OBJECT_MISSING = "object_missing"
#: The uploaded object changed after the miner completed it.
R_CHANGED = "changed_after_completion"
#: The upload could not be checked before the round's list of models was final
#: (the store kept failing); the slot is closed so the round can go ahead.
R_NOT_CHECKED = "not_checked"
#: Checking the upload failed the same unexpected way several times.
R_CHECK_FAILED = "check_failed"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ProtocolError(ValueError):
    """A request body does not have the expected shape."""


def _exact_keys(doc: object, keys: set[str], what: str) -> dict:
    if not isinstance(doc, dict):
        raise ProtocolError(f"{what} must be a JSON object")
    if set(doc) != keys:
        raise ProtocolError(f"{what} must have exactly {sorted(keys)}")
    return doc


def _positive_int(doc: dict, name: str) -> int:
    value = doc[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ProtocolError(f"{name} must be a positive integer")
    return value


def _sha256(doc: dict, name: str) -> str:
    value = doc[name]
    if not isinstance(value, str) or not _SHA256.match(value):
        raise ProtocolError(f"{name} must be 64 lowercase hex digits")
    return value


def parse_body(raw: bytes) -> object:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"body is not JSON: {exc}") from None


@dataclass(frozen=True)
class UploadRequest:
    """Ask for upload access to this round's slot, citing a payment."""

    round_id: int
    architecture: str
    weights_sha256: str
    size_bytes: int
    payment: PaymentRef

    def to_dict(self) -> dict:
        return {
            "round_id": self.round_id,
            "architecture": self.architecture,
            "weights_sha256": self.weights_sha256,
            "size_bytes": self.size_bytes,
            "payment": self.payment.to_dict(),
        }

    def body(self) -> bytes:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, doc: object) -> UploadRequest:
        doc = _exact_keys(
            doc, {"round_id", "architecture", "weights_sha256", "size_bytes", "payment"},
            "an upload request",
        )
        if not isinstance(doc["architecture"], str):
            raise ProtocolError("architecture must be a string")
        try:
            payment = PaymentRef.from_dict(doc["payment"])
        except PaymentError as exc:
            raise ProtocolError(str(exc)) from None
        return cls(
            round_id=_positive_int(doc, "round_id"),
            architecture=doc["architecture"],
            weights_sha256=_sha256(doc, "weights_sha256"),
            size_bytes=_positive_int(doc, "size_bytes"),
            payment=payment,
        )


@dataclass(frozen=True)
class CompleteRequest:
    """The upload is finished; check it."""

    round_id: int
    weights_sha256: str

    def to_dict(self) -> dict:
        return {"round_id": self.round_id, "weights_sha256": self.weights_sha256}

    def body(self) -> bytes:
        return canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, doc: object) -> CompleteRequest:
        doc = _exact_keys(doc, {"round_id", "weights_sha256"}, "a completion request")
        return cls(_positive_int(doc, "round_id"), _sha256(doc, "weights_sha256"))


@dataclass(frozen=True)
class UploadGrant:
    """Write access to exactly one object key, until ``expires_at``."""

    round_id: int
    bucket: str
    endpoint: str
    key: str
    access_key_id: str
    secret_access_key: str
    session_token: str
    expires_at: str

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, doc: object) -> UploadGrant:
        doc = _exact_keys(doc, set(cls.__dataclass_fields__), "an upload grant")
        if not all(isinstance(doc[k], str) and doc[k] for k in doc if k != "round_id"):
            raise ProtocolError("every grant field must be a non-empty string")
        return cls(round_id=_positive_int(doc, "round_id"),
                   **{k: doc[k] for k in doc if k != "round_id"})


RECEIPT_FORMAT = "signet-receipt/1"


def receipt_message(body: dict) -> bytes:
    """The exact bytes a receipt signature covers."""
    if body.get("format") != RECEIPT_FORMAT:
        raise ProtocolError(f"receipt format must be {RECEIPT_FORMAT!r}")
    return canonical_json(body)


def sign_receipt(body: dict, keypair) -> str:
    return "0x" + bytes(keypair.sign(receipt_message(body))).hex()


#: The settings a round is scored with, signed by the API hotkey and sent to
#: validators with the round's models: {format, round_id, version,
#: effective_from, settings}. ``settings`` is the full settings document of the
#: version frozen for the round (the one in force when it opened).
ROUND_SETTINGS_FORMAT = "signet-round-settings/1"


def round_settings_message(body: dict) -> bytes:
    if not isinstance(body, dict) or body.get("format") != ROUND_SETTINGS_FORMAT:
        raise ProtocolError(f"round settings format must be {ROUND_SETTINGS_FORMAT!r}")
    return canonical_json(body)


def sign_round_settings(body: dict, keypair) -> str:
    return "0x" + bytes(keypair.sign(round_settings_message(body))).hex()


def verify_round_settings(body: dict, signature: str, signer_ss58: str) -> bool:
    from signet.common.chain import verify_signature

    if not isinstance(signature, str) or not signature.startswith("0x"):
        return False
    try:
        return verify_signature(signer_ss58, round_settings_message(body),
                                bytes.fromhex(signature[2:]))
    except (ValueError, ProtocolError):
        return False


def verify_receipt(body: dict, signature: str, signer_ss58: str) -> bool:
    """Whether ``signature`` is the API hotkey's signature over ``body``."""
    from signet.common.chain import verify_signature

    if not isinstance(signature, str) or not signature.startswith("0x"):
        return False
    try:
        return verify_signature(signer_ss58, receipt_message(body), bytes.fromhex(signature[2:]))
    except (ValueError, ProtocolError):
        return False
