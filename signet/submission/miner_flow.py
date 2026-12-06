"""What ``signet miner submit``, ``check`` and ``status`` actually do.

Kept apart from the scripts so the whole sequence can be exercised against fakes:
the order of the steps is where the money is. In particular:

* every check that can refuse the file runs **before** anything is paid;
* a payment is recorded locally the moment it is final, and a later run reuses
  it instead of paying again;
* a burn is noted before it is sent; when its outcome is unknown, the next run
  looks for it on chain before paying again;
* a slot already granted for the same file is resumed, never paid for twice;
* the CLI refuses to pay inside a window where the fee is about to change, or
  when too little of the round is left to upload.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from signet.common.hashing import sha256_file
from signet.submission import protocol as P
from signet.submission.architecture import ArchitectureSpec, published_specs
from signet.submission.checks import Finding, Limits, check_layout
from signet.submission.client import ApiClient, ApiError
from signet.submission.payment import PaymentError, PaymentRef, find_fee_burn, normalize_event
from signet.submission.safetensors import Layout, SafetensorsError, read_layout
from signet.submission.settings import RAO_PER_ALPHA, SubmissionSettings
from signet.submission.state import (
    PendingBurn,
    SavedPayment,
    clear_pending,
    mark_used,
    pending_burn,
    save_payment,
    save_pending,
    unused_payments,
)

#: Do not pay when the fee terms change within this many seconds: the payment
#: could land under the new terms.
FEE_CHANGE_GUARD_SECONDS = 15 * 60

#: Do not pay with less than this left in the round: an upload that cannot
#: finish before the close wastes the fee.
MIN_UPLOAD_WINDOW_SECONDS = 30 * 60

#: A saved payment is reused only with this much of its validity left.
REUSE_MARGIN_SECONDS = 10 * 60

#: Blocks past a burn's era in which it is still looked for, for the head read
#: before sending and the node's view of it to differ a little.
PENDING_SCAN_MARGIN_BLOCKS = 8

#: Seconds per block, for telling the miner how long to wait.
BLOCK_SECONDS = 12

#: API answers worth retrying: the chain or the store was briefly unavailable,
#: or the API's node has not yet seen the block finalize.
RETRYABLE = {"payment_not_finalized", "chain_unavailable", "store_unavailable", "rate_limited",
             "unreachable"}

#: Refusals that are about the payment itself and final: a saved payment refused
#: with one of these is never offered again.
PAYMENT_UNUSABLE = {"payment_used", "wrong_payer", "underpaid", "no_fee_burn", "not_a_plain_burn",
                    "mixed_payers", "extrinsic_failed", "no_such_extrinsic", "payment_not_found",
                    "payment_too_old", "bad_payment"}


class Refused(RuntimeError):
    """The flow stopped on purpose. The message tells the miner what to do."""


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def alpha(rao: int) -> str:
    return f"{rao / RAO_PER_ALPHA:.9f}".rstrip("0").rstrip(".")


@dataclass
class CheckResult:
    layout: Layout | None
    spec: ArchitectureSpec
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.layout is not None and not self.findings


def fetch_spec(api: ApiClient, arch_id: str) -> ArchitectureSpec:
    """The API's spec for ``arch_id``, cross-checked against this package's copy."""
    doc = api.architecture(arch_id)
    spec = ArchitectureSpec.from_dict(doc["spec"])
    if spec.sha256 != doc.get("sha256"):
        raise Refused(f"the API's spec for {arch_id} does not match its own digest")
    local = published_specs().get(arch_id)
    if local is not None and local.sha256 != spec.sha256:
        raise Refused(
            f"this install's spec for {arch_id} ({local.sha256[:12]}) differs from the API's "
            f"({spec.sha256[:12]}); update signet-subnet before submitting"
        )
    return spec


def check_file(path: Path, spec: ArchitectureSpec, limits: Limits) -> CheckResult:
    try:
        layout = read_layout(path)
    except SafetensorsError as exc:
        return CheckResult(None, spec, [Finding(P.R_BAD_HEADER, str(exc))])
    except OSError as exc:
        raise Refused(f"cannot read {path}: {exc}") from None
    return CheckResult(layout, spec, check_layout(layout, spec, limits))


def choose_architecture(requested: str | None, settings: SubmissionSettings) -> str:
    accepted = list(settings.architectures)
    if requested is None:
        if len(accepted) == 1:
            return accepted[0]
        raise Refused(f"pass --architecture; this round accepts {accepted}")
    if requested not in accepted:
        raise Refused(f"this round does not accept {requested!r}; it accepts {accepted}")
    return requested


def _retrying(call: Callable[[], Any], *, attempts: int = 6, delay: float = 10.0,
              sleep: Callable[[float], None] = time.sleep) -> Any:
    for attempt in range(attempts):
        try:
            return call()
        except ApiError as exc:
            if exc.code not in RETRYABLE or attempt == attempts - 1:
                raise
            sleep(delay)
    raise AssertionError("unreachable")


@dataclass
class Wallet:
    """What the flow needs from a wallet, so tests do not need key files."""

    hotkey: str
    coldkey: str
    signer: Any                     # passed to http_auth.sign (hotkey role)
    chain_wallet: Any               # passed to submit_call (coldkey role)
    unlock_coldkey: Callable[[], None] = lambda: None


@dataclass
class Deps:
    """Everything with a side effect, injectable."""

    api: ApiClient
    connect_chain: Callable[[str], Any]
    upload: Callable[[Path, P.UploadGrant], None]
    confirm: Callable[[str], bool]
    say: Callable[[str], None] = print
    now: Callable[[], float] = time.time
    sleep: Callable[[float], None] = time.sleep
    #: The chain the fee is paid on: the miner's own choice, never the API's.
    #: A coldkey transaction is built from what the node it talks to says, so
    #: the node must be one the miner picked.
    network: str = "finney"


#: Network names the SDK knows; the API's and the miner's are compared when
#: both are one of these.
KNOWN_NETWORKS = frozenset({"finney", "test", "archive", "local", "latent-lite"})


def fee_terms(eligibility: dict, now: float) -> dict:
    """The fee to pay now, refusing when a change is close enough to bite."""
    current = eligibility["fee"]
    for upcoming in eligibility.get("fee_scheduled") or []:
        starts = _parse_time(upcoming["effective_from"]).timestamp()
        if upcoming["alpha_rao"] != current["alpha_rao"] and starts - now < FEE_CHANGE_GUARD_SECONDS:
            raise Refused(
                f"the fee changes at {upcoming['effective_from']} "
                f"(to {alpha(upcoming['alpha_rao'])} alpha); submit after that"
            )
    return current


def submit(
    *,
    deps: Deps,
    wallet: Wallet,
    weights: Path,
    architecture: str | None,
    source_hotkey: str | None,
    payment_override: PaymentRef | None,
    wait_seconds: float,
) -> dict:
    """Run a submission to its end; return the API's final view of it."""
    api, say = deps.api, deps.say
    info = api.info()
    current = api.round_current()
    round_id = int(current["round_id"])
    round_settings = SubmissionSettings.from_dict(current["settings"])
    if not current.get("submissions_open"):
        raise Refused("submissions are closed right now; see the API's settings for when they reopen")

    arch = choose_architecture(architecture, round_settings)
    spec = fetch_spec(api, arch)
    result = check_file(weights, spec, Limits.from_settings(round_settings))
    if not result.ok:
        lines = "\n".join(f"  [{f.code}] {f.message}" for f in result.findings)
        raise Refused(f"{weights} would be rejected, so nothing was paid:\n{lines}")
    size = weights.stat().st_size
    say(f"checked: {arch}, {result.layout.parameters:,} parameters, {size:,} bytes")
    say("hashing ...")
    digest = sha256_file(weights)
    say(f"sha256 {digest}")

    elig = api.eligibility()
    if int(elig["round_id"]) != round_id:
        raise Refused("the round changed while checking; run the command again")
    if not elig.get("registered"):
        raise Refused(f"hotkey {wallet.hotkey} is not registered on subnet {info['netuid']}")
    if elig.get("coldkey") != wallet.coldkey:
        raise Refused(
            f"the chain says {wallet.hotkey} belongs to {elig.get('coldkey')}, "
            f"not to this wallet's coldkey {wallet.coldkey}"
        )
    if elig.get("blacklisted"):
        raise Refused(f"coldkey {wallet.coldkey} is on the subnet owner's blacklist: validators "
                      "do not evaluate its models, so nothing was paid")

    payment: PaymentRef | None = None
    existing = elig.get("submission")
    if existing:
        same_file = existing["weights_sha256"] == digest and existing["size_bytes"] == size
        if existing["status"] == P.GRANTED and same_file and existing["architecture"] == arch:
            payment = PaymentRef.from_dict(existing["payment"])
            say(f"resuming round {round_id}: already paid ({payment.label()}), uploading again")
        elif existing["status"] == P.GRANTED:
            raise Refused(
                f"round {round_id} is already granted to this hotkey for a different file "
                f"(sha256 {existing['weights_sha256']}); one file per hotkey per round"
            )
        else:
            raise Refused(f"this hotkey already submitted in round {round_id} "
                          f"(status {existing['status']}); the next round opens at "
                          f"{current['closes_at']}")
    elif elig.get("coldkey_used_by"):
        raise Refused(f"coldkey {wallet.coldkey} already submitted in round {round_id} "
                      f"with hotkey {elig['coldkey_used_by']}; one hotkey per coldkey per round")

    now = deps.now()
    closes = _parse_time(current["closes_at"]).timestamp()
    if payment is None:
        if closes - now < MIN_UPLOAD_WINDOW_SECONDS:
            raise Refused(f"round {round_id} closes at {current['closes_at']}; too little time to "
                          "upload, so nothing was paid. Submit in the next round")
        payment = _payment(deps, wallet, elig, info, payment_override, source_hotkey, now)

    request = P.UploadRequest(round_id, arch, digest, size, payment)
    try:
        response = _retrying(lambda: api.request_upload(request), sleep=deps.sleep)
    except ApiError as exc:
        if exc.code in PAYMENT_UNUSABLE:
            # Nothing about this payment will change: keeping it as "saved"
            # would only make the next run offer it again and fail the same way.
            mark_used(payment, f"unusable: {exc.code}")
            raise Refused(f"the API refused payment {payment.label()} ({exc.code}: {exc.detail}). "
                          "It cannot pay for a submission; the next run pays afresh") from None
        raise Refused(
            f"the API refused upload access ({exc.code}: {exc.detail}). Payment {payment.label()} "
            "is saved; running this command again reuses it while it is fresh"
        ) from None
    mark_used(payment, f"{round_id}/{wallet.hotkey}")
    grant = P.UploadGrant.from_dict(response["grant"])
    say(f"uploading to {grant.key} (access expires {grant.expires_at}) ...")
    deps.upload(weights, grant)

    try:
        view = _retrying(lambda: api.complete(P.CompleteRequest(round_id, digest)),
                         sleep=deps.sleep)["submission"]
    except ApiError as exc:
        raise Refused(f"the API did not accept the upload as complete ({exc.code}: {exc.detail}); "
                      "fix that and run this command again: the slot is kept") from None
    say(f"upload complete; the API is checking it (status {view['status']})")
    return wait_for_decision(deps, round_id, view, wait_seconds)


def _payment(deps: Deps, wallet: Wallet, elig: dict, info: dict,
             override: PaymentRef | None, source_hotkey: str | None, now: float) -> PaymentRef:
    say = deps.say
    terms = fee_terms(elig, now)
    if override is not None:
        say(f"using payment {override.label()} as given")
        return override

    from signet.common import chain

    netuid = int(info["netuid"])
    source = source_hotkey or wallet.hotkey
    fee = int(terms["alpha_rao"])
    theirs = str(info.get("network") or "")
    if theirs in KNOWN_NETWORKS and deps.network in KNOWN_NETWORKS and theirs != deps.network:
        raise Refused(f"the API runs on {theirs!r}, and you would pay on {deps.network!r}; "
                      f"pass --network {theirs} if that is right. Nothing was paid")

    _resolve_pending(deps, wallet, netuid)
    max_age = int(elig["payment_max_age_seconds"])
    reuse_age = max(max_age - REUSE_MARGIN_SECONDS, max_age // 2)
    for saved in unused_payments(wallet.coldkey, max_age_seconds=reuse_age, now=now,
                                 netuid=netuid, network=deps.network):
        if saved.alpha_rao >= fee:
            say(f"reusing unused payment {saved.payment.label()} from this machine")
            return saved.payment

    say(
        f"\nSubmission fee for round {elig['round_id']}: {alpha(fee)} alpha (subnet {netuid}), "
        "burned: nobody receives it, and it is not refundable.\n"
        f"  from coldkey  {wallet.coldkey}, stake on hotkey {source}\n"
    )
    if not deps.confirm("Burn it now?"):
        raise Refused("nothing was paid")

    subtensor = deps.connect_chain(deps.network)
    have = chain.stake_alpha_rao(subtensor, coldkey=wallet.coldkey, hotkey=source, netuid=netuid)
    if have < fee:
        raise Refused(
            f"coldkey {wallet.coldkey} has {alpha(have)} alpha staked on {source} in subnet "
            f"{netuid}; the fee is {alpha(fee)}. Stake more, or pass --stake-from with a hotkey "
            "that holds enough. Nothing was paid"
        )
    wallet.unlock_coldkey()
    call = chain.fee_burn_call(netuid=netuid, hotkey=source, alpha_rao=fee)
    try:
        start = chain.current_block(subtensor)
    except chain.ChainUnavailable as exc:
        raise Refused(f"could not read the chain head ({exc}); nothing was paid") from None
    # Written before sending: whatever happens next, the next run knows a burn
    # may be on its way and looks for it before paying again.
    save_pending(PendingBurn(wallet.coldkey, source, netuid, deps.network, fee, start, deps.now()))
    say("burning (waiting for finality, about a minute) ...")
    try:
        number, block, index = chain.submit_coldkey_call(subtensor, wallet.chain_wallet, call)
    except chain.ChainCallFailed as exc:
        clear_pending(wallet.coldkey, netuid, deps.network)
        raise Refused(f"the chain refused the burn, so nothing was burned: {exc}") from None
    except chain.ChainCallOutcomeUnknown as exc:
        raise Refused(
            f"the burn was sent, but whether it landed is unknown ({exc}). Do not pay by hand: "
            "run this command again in a few minutes. It looks for this burn on chain first and "
            "uses it if it landed, so the fee is never paid twice"
        ) from None
    ref = PaymentRef(number, block, index)
    save_payment(SavedPayment(ref, wallet.coldkey, fee, deps.now(), netuid=netuid,
                              network=deps.network))
    clear_pending(wallet.coldkey, netuid, deps.network)
    say(f"burned: block {ref.block_number}, extrinsic {ref.extrinsic_index}")
    return ref


def _resolve_pending(deps: Deps, wallet: Wallet, netuid: int) -> None:
    """Settle a burn an earlier run sent without learning its outcome.

    Found on chain: saved as an unused payment, for the caller to reuse. Past
    its era and not found: it never landed, and the record is dropped. Neither
    yet: refuse to pay, since paying now could pay twice.
    """
    from signet.common import chain

    try:
        pending = pending_burn(wallet.coldkey, netuid, deps.network)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Refused(f"cannot read this coldkey's pending-burn record under ~/.signet/pending "
                      f"({exc}); nothing was paid") from None
    if pending is None:
        return
    say = deps.say
    subtensor = deps.connect_chain(deps.network)
    last = pending.from_block + chain.BURN_ERA_BLOCKS + PENDING_SCAN_MARGIN_BLOCKS
    try:
        head = chain.finalized_block(subtensor)
        say(f"an earlier burn of {alpha(pending.alpha_rao)} alpha (sent after block "
            f"{pending.from_block}) has no recorded outcome; looking for it on chain ...")
        ref = find_own_burn(subtensor, pending, upto=min(head, last))
    except chain.ChainUnavailable as exc:
        raise Refused(f"could not read the chain to look for an earlier burn ({exc}); "
                      "nothing was paid. Run this command again") from None
    if ref is not None:
        save_payment(SavedPayment(ref, pending.coldkey, pending.alpha_rao, pending.started_at,
                                  netuid=pending.netuid, network=pending.network))
        clear_pending(pending.coldkey, pending.netuid, pending.network)
        say(f"found it: block {ref.block_number}, extrinsic {ref.extrinsic_index}")
        return
    if head >= last:
        clear_pending(pending.coldkey, pending.netuid, pending.network)
        say("it never landed, so nothing was burned")
        return
    minutes = max(1, math.ceil((last - head) * BLOCK_SECONDS / 60))
    raise Refused(f"an earlier burn may still land until block {last}, about {minutes} min from "
                  "now. Run this command again after that; nothing was paid this time")


def find_own_burn(subtensor, pending: PendingBurn, *, upto: int) -> PaymentRef | None:
    """The extrinsic in blocks ``pending.from_block``..``upto`` that made this burn."""
    from signet.common import chain

    for number in range(pending.from_block, upto + 1):
        events = chain.block_events(subtensor, number)
        for raw in events:
            try:
                event = normalize_event(raw)
            except PaymentError:
                continue
            attrs = event.attributes
            if ((event.module, event.name) != ("SubtensorModule", "AlphaBurned")
                    or event.extrinsic_index is None or len(attrs) < 4
                    or str(attrs[0]) != pending.coldkey or str(attrs[1]) != pending.hotkey):
                continue
            try:
                burn = find_fee_burn(events, event.extrinsic_index, netuid=pending.netuid)
            except PaymentError:
                continue
            if burn.payer_coldkey == pending.coldkey and burn.alpha_rao >= pending.alpha_rao:
                found = chain.block_hash(subtensor, number)
                if found:
                    return PaymentRef(number, found, event.extrinsic_index)
    return None


def wait_for_decision(deps: Deps, round_id: int, view: dict, wait_seconds: float) -> dict:
    deadline = deps.now() + wait_seconds
    while view["status"] not in P.FINAL_STATES and deps.now() < deadline:
        deps.sleep(15)
        try:
            view = deps.api.my_submission(round_id)
        except ApiError as exc:
            if exc.code not in RETRYABLE:
                raise
    return view


def describe(view: dict, api_hotkey: str) -> list[str]:
    """Human-readable lines for a submission, with the receipt verified."""
    lines = [
        f"round        {view['round_id']}",
        f"hotkey       {view['hotkey']}",
        f"status       {view['status']}" + (f" ({view['reason']})" if view.get("reason") else ""),
        f"architecture {view['architecture']}",
        f"sha256       {view['weights_sha256']}",
        f"payment      block {view['payment']['block_number']}, "
        f"extrinsic {view['payment']['extrinsic_index']}, {alpha(view['alpha_paid_rao'])} alpha",
    ]
    if view.get("detail"):
        lines.append(f"detail       {view['detail']}")
    receipt = view.get("receipt")
    if receipt:
        valid = receipt.get("signer") == api_hotkey and P.verify_receipt(
            receipt["body"], receipt["signature"], api_hotkey
        )
        lines.append(f"receipt      {'signature valid' if valid else 'SIGNATURE INVALID'} "
                     f"(signed by {receipt.get('signer')})")
    if view["status"] not in P.FINAL_STATES:
        lines.append("             not decided yet; run `signet miner status` later")
    return lines
