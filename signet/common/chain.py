"""Chain access.

The subnet's on-chain surface is deliberately small: validators read the
metagraph and set weights. Miners no longer write anything here; they submit
through the owner's API (see ``signet.submission``). Everything else (manifests,
weights, scoring records) lives off-chain, bound to the chain only by the digests
inside those commitments.

Written against the bittensor v11 SDK, which reads through *namespaces*
(``subtensor.subnets.metagraph(...)``) and writes through *intents* submitted
via ``subtensor.execute(...)``. One property of v11 shapes this module more than
the spelling does: **the metagraph carries every neuron's commitment inline**, so
a validator reads the whole round's submissions in a single call rather than
making one round trip per registered hotkey. At 256 uids that is the difference
between a round starting in a second and starting in a minute. Confirmed against
finney netuid 3, which uses commitments: one call returns 256 neurons and 167
commitment records together, and ``commitments=True`` is the read's default.

``bittensor`` is imported lazily inside each function. It is a heavy import with
its own substrate stack, and the scoring, miner-preflight and re-scoring paths
must stay usable without it.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

from signet.common.commitments import Commitment, CommitmentError, is_ours

log = logging.getLogger(__name__)

@dataclass(frozen=True)
class NeuronView:
    """One registered neuron, as this subnet needs to see it.

    Only what is actually read. It carried ``stake`` and ``is_validator`` as
    well, and nothing anywhere consumed either: the weight vector is resolved
    from hotkeys and uids, and ``SetWeights`` preflights registration and the
    rate limit itself. ``stake`` was worse than unused, because building it
    crashed. See :func:`fetch_metagraph`.
    """

    uid: int
    hotkey: str


@dataclass(frozen=True)
class SubmissionRecord:
    """A parsed commitment together with who published it and when.

    The hotkey travels with the payload because it is what binds a submission to
    an identity. A manifest declaring a different hotkey than the one that
    committed it is another miner's work, and the validator rejects it on that
    basis: so the two must not be separated between reading and checking.
    """

    hotkey: str
    uid: int | None
    block: int
    commitment: Commitment


@dataclass
class MetagraphView:
    """A snapshot of the subnet at a block."""

    netuid: int
    block: int
    owner_hotkey: str
    neurons: list[NeuronView]
    submissions: list[SubmissionRecord]

    def hotkeys(self) -> list[str]:
        return [n.hotkey for n in self.neurons]

    def uid_of(self, hotkey: str) -> int | None:
        return next((n.uid for n in self.neurons if n.hotkey == hotkey), None)

    def owner_uid(self) -> int | None:
        """The uid that undistributed emissions burn to.

        Emissions the arena curve does not consume must go somewhere the
        operator controls. Resolving the owner from the metagraph rather than
        hard-coding a uid is the only way to be sure it is not a stranger who
        registered into that slot.
        """
        return self.uid_of(self.owner_hotkey)


def connect(network: str = "finney"):
    """Open a subtensor connection."""
    import bittensor as bt

    return bt.Subtensor(network)


def load_wallet(name: str, hotkey: str, path: str | None = None):
    import bittensor as bt

    if path:
        return bt.Wallet(name=name, hotkey=hotkey, path=path)
    return bt.Wallet(name=name, hotkey=hotkey)


class ChainUnavailable(RuntimeError):
    """The chain could not be read. The caller abstains; it never guesses."""


def current_block(subtensor) -> int:
    """Chain head. Raises ChainUnavailable rather than returning a stand-in:
    a round numbered from a guessed block would reuse another round's seeds."""
    try:
        return int(subtensor.block)
    except Exception as exc:
        raise ChainUnavailable(f"could not read chain head: {type(exc).__name__}: {exc}") from exc


def fetch_metagraph(subtensor, netuid: int) -> MetagraphView:
    """Read the metagraph and every commitment on it in one call.

    This used to build a ``stake`` float per neuron with
    ``float(n.total_stake)``, which raises ``TypeError`` on a real metagraph:
    ``total_stake`` is a ``Balance``, and ``Balance`` defines no ``__float__``.
    So the first call of every round died before it read a single commitment, and
    only a live chain could show it. The obvious repair is ``.tao``, and that is
    also wrong: a neuron's stake is denominated in the subnet's alpha, and
    ``Balance.tao`` raises ``UnitMismatchError`` for alpha. ``.amount`` is the
    unit-agnostic accessor, but nothing read the field, so it is gone instead.
    """
    graph = subtensor.subnets.metagraph(netuid=netuid)

    neurons = [
        NeuronView(uid=int(n.uid), hotkey=str(n.hotkey))
        for n in graph.neurons
    ]
    registered = {n.hotkey for n in neurons}

    submissions: list[SubmissionRecord] = []
    skipped = 0
    for uid, record in sorted(graph.commitments.items()):
        if getattr(record, "encrypted", False) and not getattr(record, "revealed", None):
            # Commit-reveal: the payload is timelock-encrypted and the chain
            # reveals it at its drand round. There is nothing to parse yet, and
            # guessing at the ciphertext would count as a malformed commitment.
            log.debug("uid %s holds an unrevealed commitment", uid)
            continue
        payload = getattr(record, "data", None)
        if not payload or not is_ours(payload):
            continue
        try:
            commitment = Commitment.decode(payload)
        except CommitmentError as exc:
            # One miner's malformed string must not stop a round. Most hotkeys
            # at any moment hold nothing, something from an older spec version,
            # or another convention entirely.
            skipped += 1
            log.debug("skipping malformed commitment from uid %s: %s", uid, exc)
            continue
        # The hotkey comes off the commitment, not from a uid lookup. The record
        # names the account that signed the write, which is what a submission is
        # attributed to; resolving the uid against the neuron list instead would
        # credit whoever holds that slot now, and a uid recycled between the two
        # reads pays a stranger for another miner's model.
        hotkey = str(getattr(record, "hotkey", "") or "")
        if not hotkey or hotkey not in registered:
            continue
        submissions.append(
            SubmissionRecord(
                hotkey=hotkey,
                uid=int(uid),
                block=int(getattr(record, "block", 0) or 0),
                commitment=commitment,
            )
        )

    log.info(
        "netuid %s at block %s: %d neurons, %d submissions, %d malformed",
        netuid, graph.block, len(neurons), len(submissions), skipped,
    )
    return MetagraphView(
        netuid=netuid,
        block=int(graph.block),
        owner_hotkey=str(getattr(graph, "owner_hotkey", "") or ""),
        neurons=neurons,
        submissions=submissions,
    )


def submit_weights(
    subtensor,
    wallet,
    netuid: int,
    uids: list[int],
    weights: list[float],
    version_key: int,
) -> tuple[bool, str]:
    """Submit a weight vector.

    The ``SetWeights`` intent conforms the vector to the subnet's own
    hyperparameters (max-weight clipping, u16 quantisation, minimum weight count) and chooses the plaintext or commit-reveal path from on-chain
    configuration. None of that is decided here, which is the point: a validator
    that hard-coded one path would break the day the owner enabled the other.

    Rate limiting is reported rather than raised, so a caller does not retry in a
    tight loop against a limit that only clears with time.
    """
    if len(uids) != len(weights):
        raise ValueError(f"uids/weights length mismatch: {len(uids)} vs {len(weights)}")
    if not uids:
        raise ValueError("refusing to submit an empty weight vector")

    import bittensor as bt

    try:
        result = subtensor.execute(
            bt.SetWeights(netuid=netuid, uids=uids, weights=weights, version_key=version_key),
            wallet,
        )
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        if _is_rate_limit(message):
            return False, "rate limited"
        log.exception("set_weights raised")
        return False, message

    if bool(getattr(result, "success", False)):
        return True, "weights set"
    message = str(getattr(result, "message", "") or "set_weights failed")
    return False, "rate limited" if _is_rate_limit(message) else message


def _is_rate_limit(message: str) -> bool:
    """Whether a failure is the chain's own weight rate limit.

    Matched on the message because the SDK surfaces it as an ordinary error.
    Treating it as a failure would have the validator retry every pass until the
    limit cleared; treating it as success would advance state that never landed.
    It is neither, so it gets its own answer.
    """
    lowered = message.lower().replace(" ", "")
    return "ratelimit" in lowered or "settingweightstoofast" in lowered


def resolve_weight_vector(
    weights: dict[str, float],
    metagraph: MetagraphView,
) -> tuple[list[int], list[float]]:
    """Map hotkey-keyed emission weights onto uids, burning the remainder.

    Two things happen here that the scoring layer deliberately does not do.

    A hotkey that deregistered between the round freeze and the write is
    **dropped**, not mapped to whoever now holds its uid. Paying a new registrant
    for a predecessor's work is worse than paying nobody.

    The share the arena curve did not consume is **burned to the subnet owner**
    rather than renormalised across the miners who did qualify. Renormalising
    would pay a two-miner round exactly what a full one pays, which is a standing
    incentive to suppress competition.
    """
    uids: list[int] = []
    values: list[float] = []

    for hotkey, weight in sorted(weights.items()):
        if weight <= 0.0:
            continue
        uid = metagraph.uid_of(hotkey)
        if uid is None:
            log.warning("dropping weight for deregistered hotkey %s", hotkey)
            continue
        uids.append(uid)
        values.append(float(weight))

    burn = max(0.0, 1.0 - sum(values))
    if burn > 1e-9:
        owner_uid = metagraph.owner_uid()
        if owner_uid is None:
            # A short vector would be renormalised by the chain across the paid
            # miners (exactly the redistribution the emission design forbids)
            # and inventing a burn target would hand the remainder to an
            # arbitrary neuron. Abstain instead; the caller sets no weights.
            log.error("owner hotkey not on metagraph; %.4f cannot be burned, abstaining", burn)
            return [], []
        elif owner_uid in uids:
            values[uids.index(owner_uid)] += burn
        else:
            uids.append(owner_uid)
            values.append(burn)

    return uids, values


# ---------------------------------------------------------------------------
# Submissions through the owner's API
#
# The miner's CLI signs requests and pays the fee; the API checks signatures and
# reads the payment back from chain events. Both go through here so that the
# SDK's shape is known in one place, as everything above is.
# ---------------------------------------------------------------------------


class ChainCallFailed(RuntimeError):
    """The chain did not accept an extrinsic. Nothing it did took effect."""


def sign_request(signer, *, method: str, path: str, body: bytes, receiver: str) -> dict[str, str]:
    """``btauth/1`` headers for one HTTP request, signed by ``signer``'s hotkey.

    ``signer`` is a ``Wallet`` or a keypair. ``path`` is the request target
    exactly as sent; the receiver binds the signature to one service, so a
    captured request cannot be replayed against another.
    """
    from bittensor import http_auth

    return http_auth.sign(signer, method=method, path=path, body=body, receiver_ss58=receiver)


class RequestRejected(RuntimeError):
    """A signed request did not verify. ``code`` says why, for the response."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def nonce_store(retention_seconds: float):
    """Replay protection for :func:`verify_request`: one per process."""
    from bittensor import http_auth

    return http_auth.InMemoryNonceStore(retention=retention_seconds)


def verify_request(headers, body: bytes, *, method: str, path: str, receiver: str,
                   store, max_age: float = 60.0) -> str:
    """The sr25519 hotkey that signed this request, or RequestRejected.

    The scheme is pinned to sr25519 rather than read from the request: the
    sender's address does not encode a scheme, so trusting the header would let
    a signature under a weaker scheme pass for the hotkey. The SDK only accepts
    the pin from 11.3; older ones trust the header, which is why the API pins
    its own SDK version.
    """
    from bittensor import http_auth

    sr25519 = 1
    try:
        caller = http_auth.verify(
            headers, body, method=method, path=path, self_hotkey_ss58=receiver,
            expected_crypto_type=sr25519, max_age=max_age, nonce_store=store,
        )
    except http_auth.StaleRequest as exc:
        raise RequestRejected("stale_request", f"{exc}; check this machine's clock") from None
    except http_auth.ReplayedRequest as exc:
        raise RequestRejected("replayed_request", str(exc)) from None
    except http_auth.WrongReceiver as exc:
        raise RequestRejected("wrong_receiver", str(exc)) from None
    except http_auth.AuthError as exc:
        raise RequestRejected("bad_signature", str(exc)) from None
    return str(caller.hotkey_ss58)


def keypair_from_secret(secret: str):
    """A keypair from a ``//URI``, a mnemonic, or a 0x-hex seed: how the API
    holds the hotkey it signs receipts with."""
    from bittensor.sp_core import Keypair

    secret = secret.strip()
    if secret.startswith("0x"):
        return Keypair.create_from_seed(secret)
    if len(secret.split()) >= 12:
        return Keypair.create_from_mnemonic(secret)
    return Keypair.create_from_uri(secret)


def verify_signature(ss58: str, message: bytes, signature: bytes) -> bool:
    """Whether ``signature`` is ``ss58``'s sr25519 signature over ``message``."""
    from bittensor.sp_core import Keypair

    try:
        return bool(Keypair(ss58_address=ss58).verify(message, signature))
    except Exception:  # noqa: BLE001, a malformed address or signature is just invalid
        return False


def stake_alpha_rao(subtensor, *, coldkey: str, hotkey: str, netuid: int) -> int:
    """Alpha ``coldkey`` has staked on ``hotkey`` in ``netuid``, in rao."""
    balance = subtensor.staking.get(coldkey, hotkey, netuid)
    return int(getattr(balance, "rao", balance))


def fee_payment_call(
    subtensor, *, netuid: int, fee_hotkey: str, fee_coldkey: str, alpha_rao: int,
    source_hotkey: str,
):
    """The call that pays a submission fee; see ``signet.submission.payment``.

    A ``transfer_stake`` to the fee coldkey on the fee hotkey, preceded by a
    ``move_stake`` when the miner's alpha sits on another hotkey. ``batch_all``
    makes the two atomic: the move never lands without the transfer.
    """
    from bittensor._generated.calls import SubtensorModule, Utility

    transfer = SubtensorModule.transfer_stake(
        destination_coldkey=fee_coldkey, hotkey=fee_hotkey,
        origin_netuid=netuid, destination_netuid=netuid, alpha_amount=alpha_rao,
    )
    if source_hotkey == fee_hotkey:
        return transfer
    move = SubtensorModule.move_stake(
        origin_hotkey=source_hotkey, destination_hotkey=fee_hotkey,
        origin_netuid=netuid, destination_netuid=netuid, alpha_amount=alpha_rao,
    )
    # Nested calls must be composed first: batch_all rejects raw call tuples
    # with "expected an enum variant".
    return Utility.batch_all(calls=[subtensor.compose(move), subtensor.compose(transfer)])


def submit_coldkey_call(subtensor, wallet, call) -> tuple[int, str, int]:
    """Sign with the coldkey, wait for finality; return (block, block hash, index).

    Submitted in the clear: an MEV-shielded carrier would put the call inside an
    encrypted wrapper, and the API finds a payment by its block and extrinsic
    index. ``shielded`` only exists on newer SDKs, and on those only account
    registration defaults to shielding, so it is passed when it exists.
    """
    kwargs = {"signer": "coldkey", "wait_for_inclusion": True, "wait_for_finalization": True}
    try:
        if "shielded" in inspect.signature(subtensor.submit_call).parameters:
            kwargs["shielded"] = False
    except (TypeError, ValueError):
        pass
    result = subtensor.submit_call(call, wallet, **kwargs)
    if not bool(getattr(result, "success", False)):
        raise ChainCallFailed(str(getattr(result, "error", None) or getattr(result, "message", "")
                                  or "the extrinsic failed"))
    extrinsic_id = str(getattr(result, "extrinsic_id", "") or "")
    block_hash = str(getattr(result, "block_hash", "") or "").lower()
    try:
        number, index = (int(part) for part in extrinsic_id.split("-"))
    except ValueError:
        raise ChainCallFailed(
            f"the extrinsic landed in block {block_hash} but its position could not be read "
            f"({extrinsic_id!r})"
        ) from None
    return number, block_hash, index


def finalized_block(subtensor) -> int:
    try:
        return int(subtensor.finalized_block)
    except Exception as exc:
        raise ChainUnavailable(f"could not read the finalized head: {exc}") from exc


def block_hash(subtensor, number: int) -> str | None:
    """The hash of block ``number``, lowercase, or None if there is none."""
    try:
        info = subtensor.block_info(block=number)
    except Exception as exc:
        raise ChainUnavailable(f"could not read block {number}: {exc}") from exc
    return None if info is None else str(info.hash).lower()


def block_timestamp(subtensor, number: int) -> datetime:
    try:
        stamp = subtensor.timestamp(block=number)
    except Exception as exc:
        raise ChainUnavailable(f"could not read the time of block {number}: {exc}") from exc
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)


def block_events(subtensor, number: int) -> list:
    """Every ``System.Events`` record of a block, undecoded beyond the SDK's own."""
    from bittensor._generated import storage

    try:
        events = subtensor.query(storage.System.Events, block=number)
    except Exception as exc:
        raise ChainUnavailable(f"could not read the events of block {number}: {exc}") from exc
    events = getattr(events, "value", events)
    return list(events or [])


def _account(value) -> str | None:
    value = getattr(value, "value", value)
    return str(value) if value else None


def hotkey_owner(subtensor, hotkey: str, *, block: int | None = None) -> str | None:
    """The coldkey that owns ``hotkey`` (at ``block``), or None if nobody does."""
    from bittensor._generated import storage

    try:
        owner = _account(subtensor.query(storage.SubtensorModule.Owner, [hotkey], block=block))
    except Exception as exc:
        raise ChainUnavailable(f"could not read the owner of {hotkey}: {exc}") from exc
    # An unowned hotkey reads back as the all-zero account.
    return None if owner in (None, "5C4hrfjw9DjXZTzV3MwzrrAr9P1MJhSrvWGWqi1eSuyUpnhM") else owner


def registered_uid(subtensor, netuid: int, hotkey: str) -> int | None:
    from bittensor._generated import storage

    try:
        uid = subtensor.query(storage.SubtensorModule.Uids, [netuid, hotkey])
    except Exception as exc:
        raise ChainUnavailable(f"could not read the uid of {hotkey}: {exc}") from exc
    uid = getattr(uid, "value", uid)
    return None if uid is None else int(uid)


def stake_transfers_enabled(subtensor, netuid: int) -> bool:
    """``TransferToggle``: off means every ``transfer_stake`` fails, fee included."""
    from bittensor._generated import storage

    try:
        value = subtensor.query(storage.SubtensorModule.TransferToggle, [netuid])
    except Exception as exc:
        raise ChainUnavailable(f"could not read TransferToggle: {exc}") from exc
    return bool(getattr(value, "value", value))
