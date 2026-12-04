"""What the miner's CLI remembers between runs.

A payment is money already spent, so it is written down the moment it lands,
before anything else can fail. If the CLI is interrupted after paying (the API
is unreachable, the upload breaks, the laptop sleeps) the next run finds the
payment and uses it instead of paying again. The API accepts a payment for any
hotkey of the coldkey that made it, until it is used or older than the
settings' ``payment_max_age_seconds``.

A burn is also noted *before* it is sent (``~/.signet/pending/``). If the CLI
never learns whether it landed (the connection drops while waiting, the process
is killed), the next run looks for it on chain before paying again, so one
submission is never paid for twice.

A payment is offered only to an API on the subnet and network it was made on:
a burn on one subnet cannot pay on another, and offering it would only get it
refused and written off.

Stored under ``~/.signet/`` with mode 0600. Nothing here is secret (payments are
public on chain), but it is the miner's own record.
"""

from __future__ import annotations

import hashlib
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
    #: Where it was paid. None on records written before these were kept.
    netuid: int | None = None
    network: str | None = None

    def to_dict(self) -> dict:
        return {
            "payment": self.payment.to_dict(),
            "coldkey": self.coldkey,
            "alpha_rao": self.alpha_rao,
            "paid_at": self.paid_at,
            "used_for": self.used_for,
            "netuid": self.netuid,
            "network": self.network,
        }

    @classmethod
    def from_dict(cls, doc: dict) -> SavedPayment:
        netuid = doc.get("netuid")
        return cls(
            PaymentRef.from_dict(doc["payment"]), str(doc["coldkey"]), int(doc["alpha_rao"]),
            float(doc["paid_at"]), doc.get("used_for"),
            None if netuid is None else int(netuid), doc.get("network"),
        )

    def made_on(self, netuid: int, network: str) -> bool:
        """Whether this payment can pay on ``netuid`` of ``network``."""
        return (self.netuid in (None, netuid)) and (self.network in (None, network))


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


def unused_payments(coldkey: str, *, max_age_seconds: int, now: float | None = None,
                    netuid: int | None = None, network: str | None = None) -> list[SavedPayment]:
    """Payments by ``coldkey`` not yet used and young enough to be accepted, newest
    first; only those made on ``netuid`` of ``network`` when they are given."""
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
        if saved.coldkey != coldkey or saved.used_for is not None:
            continue
        if now - saved.paid_at >= max_age_seconds:
            continue
        if netuid is not None and network is not None and not saved.made_on(netuid, network):
            continue
        found.append(saved)
    return sorted(found, key=lambda s: s.paid_at, reverse=True)


# --------------------------------------------------------------- pending burns


@dataclass(frozen=True)
class PendingBurn:
    """A burn about to be sent, or sent with no answer yet.

    ``from_block`` is the chain head read just before sending: the extrinsic can
    only land in that block or the ones after it, for as long as its era lasts.
    """

    coldkey: str
    hotkey: str              # whose stake is burned (--stake-from, or the mining hotkey)
    netuid: int
    network: str
    alpha_rao: int
    from_block: int
    started_at: float

    def to_dict(self) -> dict:
        return {
            "coldkey": self.coldkey, "hotkey": self.hotkey, "netuid": self.netuid,
            "network": self.network, "alpha_rao": self.alpha_rao,
            "from_block": self.from_block, "started_at": self.started_at,
        }

    @classmethod
    def from_dict(cls, doc: dict) -> PendingBurn:
        return cls(str(doc["coldkey"]), str(doc["hotkey"]), int(doc["netuid"]),
                   str(doc["network"]), int(doc["alpha_rao"]), int(doc["from_block"]),
                   float(doc["started_at"]))


def _pending_path(coldkey: str, netuid: int, network: str) -> Path:
    where = hashlib.sha256(network.encode()).hexdigest()[:12]
    return state_dir() / "pending" / f"{coldkey}-{netuid}-{where}.json"


def save_pending(pending: PendingBurn) -> Path:
    path = _pending_path(pending.coldkey, pending.netuid, pending.network)
    _write_private(path, pending.to_dict())
    return path


def pending_burn(coldkey: str, netuid: int, network: str) -> PendingBurn | None:
    """The pending burn, if any. An unreadable record raises: paying again on a
    guess is exactly what the record exists to prevent."""
    path = _pending_path(coldkey, netuid, network)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return PendingBurn.from_dict(json.loads(text))


def clear_pending(coldkey: str, netuid: int, network: str) -> None:
    _pending_path(coldkey, netuid, network).unlink(missing_ok=True)
