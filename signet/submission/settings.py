"""The submission settings the owner can change while the API is running.

One document holds every value an owner may tune: the fee and where it goes, the
accepted architectures, the size and parameter limits, the evaluation time limit
and the upload windows. The API stores every version it has ever had and never
edits one, so what applied to any past submission can always be shown.

Two timing rules make a change predictable for miners:

* **Notice.** A new version takes effect no sooner than ``NOTICE_SECONDS`` after
  it is posted, so nobody pays one fee and is judged against another. The one
  exception is a version whose only difference from the one in force is
  ``submissions_open``: closing (or reopening) intake is an emergency control and
  applies at once.
* **Supersession.** The version in force at a moment is the highest-numbered one
  whose ``effective_from`` has passed. A version posted later therefore wins over
  an older one still waiting to take effect, which is what an owner who posts a
  correction expects.

Which version governs what:

* the **fee** (amount, fee hotkey, fee coldkey) is the one in force at the
  payment's block;
* ``submissions_open`` and the upload windows are the ones in force now;
* **limits** (architectures, dtypes, size, parameters, evaluation time) are
  frozen per round: the version in force when the round opened.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass

from signet.common.hashing import canonical_json
from signet.submission.architecture import ID_PATTERN
from signet.submission.safetensors import FLOAT_DTYPES

SETTINGS_FORMAT = "signet-settings/1"

#: Minimum delay between posting a version and it taking effect.
NOTICE_SECONDS = 3600

#: The fields that may change without notice.
IMMEDIATE_FIELDS = frozenset({"submissions_open"})

#: Shape of an SS58 address on Bittensor: base58, prefix 42 ("5..."). The API
#: decodes addresses fully before using them; this only catches typos early.
_SS58 = re.compile(r"^5[1-9A-HJ-NP-Za-km-z]{46,47}$")

RAO_PER_ALPHA = 1_000_000_000

#: Bounds for every numeric field: (minimum, maximum).
BOUNDS: dict[str, tuple[int, int]] = {
    "fee_alpha_rao": (1, 10**18),
    "max_model_bytes": (1 << 20, 1 << 40),
    "max_parameters": (1, 10**13),
    "eval_time_limit_seconds": (60, 7 * 86400),
    "payment_max_age_seconds": (300, 86400),
    # Cloudflare caps a temporary credential at seven days.
    "upload_credential_ttl_seconds": (900, 7 * 86400),
    "complete_grace_seconds": (0, 6 * 3600),
}


class SettingsError(ValueError):
    """A settings document is malformed or out of bounds."""


@dataclass(frozen=True)
class SubmissionSettings:
    submissions_open: bool
    fee_alpha_rao: int
    fee_hotkey: str
    fee_coldkey: str
    architectures: tuple[str, ...]
    allowed_dtypes: tuple[str, ...]
    max_model_bytes: int
    max_parameters: int
    eval_time_limit_seconds: int
    payment_max_age_seconds: int
    upload_credential_ttl_seconds: int
    complete_grace_seconds: int

    def to_dict(self) -> dict:
        doc = asdict(self)
        doc["architectures"] = list(self.architectures)
        doc["allowed_dtypes"] = list(self.allowed_dtypes)
        return {"format": SETTINGS_FORMAT, **doc}

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict())).hexdigest()

    @property
    def fee_alpha(self) -> float:
        return self.fee_alpha_rao / RAO_PER_ALPHA

    def changed_fields(self, other: SubmissionSettings) -> set[str]:
        mine, theirs = self.to_dict(), other.to_dict()
        return {key for key in mine if mine[key] != theirs[key]}

    def needs_notice(self, in_force: SubmissionSettings | None) -> bool:
        """Whether this version, replacing ``in_force``, must wait NOTICE_SECONDS."""
        if in_force is None:
            return False
        return not self.changed_fields(in_force) <= IMMEDIATE_FIELDS

    @classmethod
    def from_dict(cls, doc: object) -> SubmissionSettings:
        if not isinstance(doc, dict):
            raise SettingsError("settings must be a JSON object")
        doc = dict(doc)
        if doc.pop("format", SETTINGS_FORMAT) != SETTINGS_FORMAT:
            raise SettingsError(f"settings format must be {SETTINGS_FORMAT!r}")
        names = set(cls.__dataclass_fields__)
        missing, unknown = names - doc.keys(), doc.keys() - names
        if missing or unknown:
            raise SettingsError(
                f"missing fields {sorted(missing)}, unknown fields {sorted(unknown)}"
                if missing and unknown else
                f"missing fields {sorted(missing)}" if missing else
                f"unknown fields {sorted(unknown)}"
            )

        if not isinstance(doc["submissions_open"], bool):
            raise SettingsError("submissions_open must be true or false")
        for name, (low, high) in BOUNDS.items():
            value = doc[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise SettingsError(f"{name} must be an integer")
            if not low <= value <= high:
                raise SettingsError(f"{name}={value} is outside [{low}, {high}]")
        for name in ("fee_hotkey", "fee_coldkey"):
            if not isinstance(doc[name], str) or not _SS58.match(doc[name]):
                raise SettingsError(f"{name} is not an SS58 address")

        architectures = doc["architectures"]
        if not isinstance(architectures, list) or not all(
            isinstance(a, str) and ID_PATTERN.match(a) for a in architectures
        ):
            raise SettingsError("architectures must be a list of architecture ids")
        if len(set(architectures)) != len(architectures):
            raise SettingsError("architectures lists an id twice")
        if doc["submissions_open"] and not architectures:
            raise SettingsError("submissions cannot be open with no architecture accepted")

        dtypes = doc["allowed_dtypes"]
        if not isinstance(dtypes, list) or not dtypes or not all(
            isinstance(d, str) for d in dtypes
        ):
            raise SettingsError("allowed_dtypes must be a non-empty list")
        unknown_dtypes = set(dtypes) - FLOAT_DTYPES
        if unknown_dtypes:
            raise SettingsError(f"allowed_dtypes may only name {sorted(FLOAT_DTYPES)}")
        if len(set(dtypes)) != len(dtypes):
            raise SettingsError("allowed_dtypes lists a dtype twice")

        return cls(
            submissions_open=doc["submissions_open"],
            fee_alpha_rao=doc["fee_alpha_rao"],
            fee_hotkey=doc["fee_hotkey"],
            fee_coldkey=doc["fee_coldkey"],
            architectures=tuple(architectures),
            allowed_dtypes=tuple(dtypes),
            max_model_bytes=doc["max_model_bytes"],
            max_parameters=doc["max_parameters"],
            eval_time_limit_seconds=doc["eval_time_limit_seconds"],
            payment_max_age_seconds=doc["payment_max_age_seconds"],
            upload_credential_ttl_seconds=doc["upload_credential_ttl_seconds"],
            complete_grace_seconds=doc["complete_grace_seconds"],
        )
