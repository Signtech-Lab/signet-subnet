"""What the miner's CLI remembers between runs.

A payment is money already spent, so it is written down the moment it lands,
before anything else can fail. If the CLI is interrupted after paying (the API
is unreachable, the upload breaks, the laptop sleeps) the next run finds the
payment and uses it instead of paying again. The API accepts a payment for any
hotkey of the coldkey that made it, until it is used or older than the
settings' ``payment_max_age_seconds``.

Stored under ``~/.signet/payments/`` with mode 0600. Nothing here is secret
(payments are public on chain), but it is the miner's own record.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from signet.submission.payment import PaymentRef


def state_dir() -> Path:
    return Path(os.environ.get("SIGNET_STATE_DIR") or Path.home() / ".signet")


@dataclass(frozen=True)
class SavedPayment:
    payment: PaymentRef
    coldkey: str
    alpha_rao: int
    paid_at: float
    used_for: str | None = None

    def to_dict(self) -> dict:
        return {
            "payment": self.payment.to_dict(),
            "coldkey": self.coldkey,
            "alpha_rao": self.alpha_rao,
            "paid_at": self.paid_at,
            "used_for": self.used_for,
        }

    @classmethod
    def from_dict(cls, doc: dict) -> SavedPayment:
        return cls(
            PaymentRef.from_dict(doc["payment"]), str(doc["coldkey"]), int(doc["alpha_rao"]),
            float(doc["paid_at"]), doc.get("used_for"),
        )


def _payments_dir() -> Path:
    return state_dir() / "payments"


def _write_private(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def save_payment(saved: SavedPayment) -> Path:
    path = _payments_dir() / f"{saved.payment.label()}.json"
    _write_private(path, saved.to_dict())
    return path


def mark_used(payment: PaymentRef, used_for: str) -> None:
    path = _payments_dir() / f"{payment.label()}.json"
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["used_for"] = used_for
        _write_private(path, doc)


def unused_payments(coldkey: str, *, max_age_seconds: int, now: float | None = None) -> list[SavedPayment]:
    """Payments by ``coldkey`` not yet used and young enough to be accepted, newest first."""
    now = time.time() if now is None else now
    found = []
    directory = _payments_dir()
    if not directory.is_dir():
        return []
    for path in directory.glob("*.json"):
        try:
            saved = SavedPayment.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if saved.coldkey == coldkey and saved.used_for is None and now - saved.paid_at < max_age_seconds:
            found.append(saved)
    return sorted(found, key=lambda s: s.paid_at, reverse=True)
