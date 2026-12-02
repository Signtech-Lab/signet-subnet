"""The submission fee, and how a payment is proven from chain events.

The fee is Signet alpha that ends up **owned by the owner's fee coldkey, staked
on the owner's fee hotkey**. Only one call changes who owns stake:
``SubtensorModule.transfer_stake``. Moving stake to the fee hotkey
(``move_stake``) or staking to it (``add_stake``) leaves the miner owning it and
free to take it back, so neither is a payment, and a verifier that accepted
either would be accepting a deposit the miner can withdraw.

So the miner's CLI submits one atomic batch, signed by the coldkey that owns the
mining hotkey:

    Utility.batch_all([
        move_stake(origin_hotkey=<where the miner's alpha is>, destination_hotkey=FEE_HOTKEY,
                   origin_netuid=N, destination_netuid=N, alpha_amount=FEE),
        transfer_stake(destination_coldkey=FEE_COLDKEY, hotkey=FEE_HOTKEY,
                       origin_netuid=N, destination_netuid=N, alpha_amount=FEE),
    ])

and the API proves the payment from that extrinsic's events alone, so it does
not matter how the call was wrapped (batch, proxy, multisig). Verified against
real finney extrinsics, a same-subnet ``transfer_stake`` emits, in order:

    StakeRemoved(origin_coldkey, hotkey, tao, alpha, netuid, fee)
    StakeAdded(destination_coldkey, hotkey, tao, alpha, netuid, fee)
    StakeTransferred(origin_coldkey, destination_coldkey, hotkey,
                     origin_netuid, destination_netuid, tao)

The last field of ``StakeTransferred`` is the **TAO value**, not alpha. The
alpha received is read from the ``StakeAdded`` just before it. A same-subnet
transfer and a same-subnet move are not swapped through the pool, so the alpha
removed equals the alpha added exactly (checked on finney for both calls).

Events only exist for calls that succeeded, and a failed ``batch_all`` reverts
everything, so a matching event is proof the transfer happened.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_HASH = re.compile(r"^0x[0-9a-f]{64}$")


class PaymentError(ValueError):
    """A payment does not prove the fee was paid. ``code`` says why."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PaymentRef:
    """Where a payment is on chain: one extrinsic in one finalized block."""

    block_number: int
    block_hash: str
    extrinsic_index: int

    def to_dict(self) -> dict:
        return {
            "block_number": self.block_number,
            "block_hash": self.block_hash,
            "extrinsic_index": self.extrinsic_index,
        }

    @classmethod
    def from_dict(cls, doc: object) -> PaymentRef:
        if not isinstance(doc, dict) or set(doc) != {
            "block_number", "block_hash", "extrinsic_index"
        }:
            raise PaymentError("bad_payment", "payment must have block_number, block_hash, extrinsic_index")
        number, block_hash, index = doc["block_number"], doc["block_hash"], doc["extrinsic_index"]
        for name, value in (("block_number", number), ("extrinsic_index", index)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PaymentError("bad_payment", f"{name} must be a non-negative integer")
        if not isinstance(block_hash, str) or not _HASH.match(block_hash.lower()):
            raise PaymentError("bad_payment", "block_hash must be 0x and 64 hex digits")
        return cls(number, block_hash.lower(), index)

    def label(self) -> str:
        return f"{self.block_number}-{self.extrinsic_index}"


@dataclass(frozen=True)
class FeeTransfer:
    """What one extrinsic paid to the fee account."""

    payer_coldkey: str
    alpha_rao: int
    tao_rao: int
    transfers: int


@dataclass(frozen=True)
class Event:
    module: str
    name: str
    attributes: tuple
    extrinsic_index: int | None


def normalize_event(raw: object) -> Event:
    """One ``System.Events`` record, in either shape the SDK has returned.

    v11 yields ``{"extrinsic_idx": i, "event": {"module_id", "event_id",
    "attributes"}}``; some decoders flatten the inner dict into the outer one or
    report the index as ``phase: {"ApplyExtrinsic": i}``. Attributes arrive as a
    tuple, or as a dict in declaration order.
    """
    if not isinstance(raw, dict):
        raise PaymentError("bad_event", f"unexpected event record {type(raw).__name__}")
    inner = raw.get("event") if isinstance(raw.get("event"), dict) else raw
    attrs = inner.get("attributes")
    if isinstance(attrs, dict):
        attrs = tuple(attrs.values())
    elif isinstance(attrs, (list, tuple)):
        attrs = tuple(attrs)
    elif attrs is None:
        attrs = ()
    else:
        attrs = (attrs,)
    index = raw.get("extrinsic_idx")
    if index is None:
        phase = raw.get("phase")
        if isinstance(phase, dict):
            index = phase.get("ApplyExtrinsic")
    return Event(
        module=str(inner.get("module_id") or ""),
        name=str(inner.get("event_id") or ""),
        attributes=attrs,
        extrinsic_index=None if index is None else int(index),
    )


def _int(value: object) -> int:
    if isinstance(value, bool):
        raise PaymentError("bad_event", "boolean where an amount was expected")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    raise PaymentError("bad_event", f"cannot read {value!r} as an amount")


def find_fee_transfer(
    events: Iterable[object],
    extrinsic_index: int,
    *,
    netuid: int,
    fee_hotkey: str,
    fee_coldkey: str,
) -> FeeTransfer:
    """Total alpha one extrinsic transferred to the fee account on ``netuid``.

    Raises PaymentError when the extrinsic failed, or moved nothing to the fee
    account, or when its transfers came from more than one coldkey.
    """
    mine = [e for e in map(normalize_event, events) if e.extrinsic_index == extrinsic_index]
    if not mine:
        raise PaymentError("no_such_extrinsic", f"block has no events for extrinsic {extrinsic_index}")
    names = {(e.module, e.name) for e in mine}
    if ("System", "ExtrinsicFailed") in names or ("System", "ExtrinsicSuccess") not in names:
        raise PaymentError("extrinsic_failed", "the payment extrinsic did not succeed")

    payers: set[str] = set()
    alpha = tao = count = 0
    last_added: Event | None = None
    for event in mine:
        if event.module != "SubtensorModule":
            continue
        if event.name == "StakeAdded":
            last_added = event
            continue
        if event.name != "StakeTransferred":
            continue
        if len(event.attributes) < 6:
            raise PaymentError("bad_event", "StakeTransferred has fewer fields than expected")
        origin_ck, dest_ck, hotkey, origin_net, dest_net, tao_value = event.attributes[:6]
        if not (
            str(dest_ck) == fee_coldkey and str(hotkey) == fee_hotkey
            and _int(origin_net) == netuid and _int(dest_net) == netuid
        ):
            continue
        added = last_added
        if (
            added is None or len(added.attributes) < 5
            or str(added.attributes[0]) != fee_coldkey
            or str(added.attributes[1]) != fee_hotkey
            or _int(added.attributes[4]) != netuid
        ):
            raise PaymentError("bad_event", "a fee transfer has no matching StakeAdded before it")
        payers.add(str(origin_ck))
        alpha += _int(added.attributes[3])
        tao += _int(tao_value)
        count += 1
        last_added = None

    if not count:
        raise PaymentError(
            "no_fee_transfer",
            f"the extrinsic transferred no stake to {fee_coldkey} on {fee_hotkey} in subnet {netuid}",
        )
    if len(payers) != 1:
        raise PaymentError("mixed_payers", "the fee transfers in this extrinsic come from several coldkeys")
    return FeeTransfer(payers.pop(), alpha, tao, count)


def check_fee(transfer: FeeTransfer, *, payer_coldkey: str, fee_alpha_rao: int) -> None:
    """The transfer came from the right coldkey and covers the fee."""
    if transfer.payer_coldkey != payer_coldkey:
        raise PaymentError(
            "wrong_payer",
            f"paid by {transfer.payer_coldkey}, but the hotkey belongs to {payer_coldkey}",
        )
    if transfer.alpha_rao < fee_alpha_rao:
        raise PaymentError(
            "underpaid", f"paid {transfer.alpha_rao} rao of alpha, the fee is {fee_alpha_rao}"
        )
