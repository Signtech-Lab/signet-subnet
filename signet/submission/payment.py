"""The submission fee, and how a payment is proven from chain events.

The fee is Signet alpha **burned** by the coldkey that owns the mining hotkey.
Nobody receives it: the owner gains nothing from a submission, and no account
has to stay open to collect fees. The miner's CLI submits one call, signed by
that coldkey:

    SubtensorModule.burn_alpha(hotkey=<a hotkey the coldkey has alpha staked on>,
                               amount=FEE, netuid=N)

and the API proves the payment from that extrinsic's events alone, so it does
not matter how the call was wrapped (batch, proxy, multisig). ``burn_alpha``
emits (finney runtime metadata, spec 498):

    AlphaBurned(coldkey, hotkey, amount, subnet_id)

"Alpha have been burned without reducing AlphaOut": the alpha leaves the
coldkey's stake for good. ``recycle_alpha`` (``AlphaRecycled``) returns alpha to
the subnet's issuance instead, so it is not accepted as a burn, and neither is
moving or transferring stake.

Events only exist for calls that succeeded, and a failed ``batch_all`` reverts
everything, so a matching event is proof the burn happened.

``AlphaBurned`` alone is not proof the alpha is gone for good, though.
``mint_gamma_with_stake`` burns stake "as ``burn_alpha`` does" and emits the
same event, then credits the signer gamma of that value, which can be spent or
sent on. So an extrinsic that also emits a gamma event pays nothing: the miner
would get the fee back. (Gamma minting is off for a subnet until its owner or
root turns it on; this holds either way.)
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
class FeeBurn:
    """What one extrinsic burned on the subnet."""

    payer_coldkey: str
    alpha_rao: int
    burns: int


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


def find_fee_burn(events: Iterable[object], extrinsic_index: int, *, netuid: int) -> FeeBurn:
    """Total alpha one extrinsic burned on ``netuid``.

    Raises PaymentError when the extrinsic failed, or burned nothing on the
    subnet, or when its burns came from more than one coldkey.
    """
    mine = [e for e in map(normalize_event, events) if e.extrinsic_index == extrinsic_index]
    if not mine:
        raise PaymentError("no_such_extrinsic", f"block has no events for extrinsic {extrinsic_index}")
    names = {(e.module, e.name) for e in mine}
    if ("System", "ExtrinsicFailed") in names or ("System", "ExtrinsicSuccess") not in names:
        raise PaymentError("extrinsic_failed", "the payment extrinsic did not succeed")
    gamma = sorted({e.name for e in mine if "gamma" in e.name.lower()})
    if gamma:
        raise PaymentError(
            "not_a_plain_burn",
            f"the extrinsic also emitted {', '.join(gamma)}: alpha turned into gamma keeps its "
            "value, so it does not pay the fee. Pay with burn_alpha alone",
        )

    payers: set[str] = set()
    alpha = count = 0
    for event in mine:
        if event.module != "SubtensorModule" or event.name != "AlphaBurned":
            continue
        if len(event.attributes) < 4:
            raise PaymentError("bad_event", "AlphaBurned has fewer fields than expected")
        coldkey, _hotkey, amount, subnet = event.attributes[:4]
        if _int(subnet) != netuid:
            continue
        payers.add(str(coldkey))
        alpha += _int(amount)
        count += 1

    if not count:
        raise PaymentError("no_fee_burn", f"the extrinsic burned no alpha in subnet {netuid}")
    if len(payers) != 1:
        raise PaymentError("mixed_payers", "the burns in this extrinsic come from several coldkeys")
    return FeeBurn(payers.pop(), alpha, count)


def check_fee(burn: FeeBurn, *, payer_coldkey: str, fee_alpha_rao: int) -> None:
    """The burn came from the right coldkey and covers the fee."""
    if burn.payer_coldkey != payer_coldkey:
        raise PaymentError(
            "wrong_payer",
            f"burned by {burn.payer_coldkey}, but the hotkey belongs to {payer_coldkey}",
        )
    if burn.alpha_rao < fee_alpha_rao:
        raise PaymentError(
            "underpaid", f"burned {burn.alpha_rao} rao of alpha, the fee is {fee_alpha_rao}"
        )
