"""Chain access.

The subnet's on-chain surface is deliberately small: miners write one commitment,
validators read all commitments and set weights. Everything else (manifests,
weights, images, scoring records) lives off-chain, bound to the chain only by
the digests inside those commitments.

Written against the bittensor v11 SDK, which reads through *namespaces*
(``subtensor.subnets.metagraph(...)``) and writes through *intents* submitted
via ``subtensor.execute(...)``. One property of v11 shapes this module more than
the spelling does: **the metagraph carries every neuron's commitment inline**, so
a validator reads the whole round's submissions in a single call rather than
making one round trip per registered hotkey. At 256 uids that is the difference
between a round starting in a second and starting in a minute.

``bittensor`` is imported lazily inside each function. It is a heavy import with
its own substrate stack, and the scoring, miner-preflight and re-scoring paths
must stay usable without it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from signet.common.commitments import Commitment, CommitmentError, is_ours

log = logging.getLogger(__name__)

#: The commitments pallet stores the payload in a single ``Raw<len>`` field.
#: 128 bytes is the ceiling the payload grammar is designed against.
MAX_RAW_FIELD_BYTES = 128


@dataclass(frozen=True)
class NeuronView:
    """One registered neuron, as this subnet needs to see it."""

    uid: int
    hotkey: str
    stake: float
    is_validator: bool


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


def load_wallet(name: str, hotkey: str):
    import bittensor as bt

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
    """Read the metagraph and every commitment on it in one call."""
    graph = subtensor.subnets.metagraph(netuid=netuid)

    neurons = [
        NeuronView(
            uid=int(n.uid),
            hotkey=str(n.hotkey),
            stake=float(getattr(n, "total_stake", 0.0) or 0.0),
            is_validator=bool(getattr(n, "validator_permit", False)),
        )
        for n in graph.neurons
    ]
    uid_to_hotkey = {n.uid: n.hotkey for n in neurons}

    submissions: list[SubmissionRecord] = []
    skipped = 0
    for uid, record in sorted(graph.commitments.items()):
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
        hotkey = uid_to_hotkey.get(int(uid))
        if hotkey is None:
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


def fetch_commitments(subtensor, netuid: int) -> tuple[dict[str, str], set[str]]:
    """Every hotkey's raw commitment payload, unparsed, plus who is registered.

    :func:`fetch_metagraph` is the validator's view: it keeps only this subnet's
    manifest commitments and parses them. The grant service needs the opposite,
    because a grant request occupies the same one commitment slot under a
    different magic string, so filtering to manifests here would hide every
    request. Both read the same single metagraph call.

    The registered set travels with the payloads rather than being fetched again:
    a hotkey that deregistered between the two reads would otherwise be served a
    credential for a slot nobody is accountable for.
    """
    graph = subtensor.subnets.metagraph(netuid=netuid)
    uid_to_hotkey = {int(n.uid): str(n.hotkey) for n in graph.neurons}

    payloads: dict[str, str] = {}
    for uid, record in sorted(graph.commitments.items()):
        payload = getattr(record, "data", None)
        hotkey = uid_to_hotkey.get(int(uid))
        if not payload or hotkey is None:
            continue
        payloads[hotkey] = str(payload)

    return payloads, set(uid_to_hotkey.values())


def write_commitment(subtensor, wallet, netuid: int, commitment: Commitment) -> tuple[bool, str]:
    """Publish a miner's commitment.

    v11 exposes no ``set_commitment`` intent, so the Commitments call is composed
    directly and submitted through the raw-call path. The payload goes in one
    ``Raw<len>`` field, which is what the pallet's ``CommitmentInfo`` expects and
    what :func:`fetch_metagraph` decodes back.

    Signed with the **hotkey**: a commitment is a statement by the neuron, and
    the default signer is the coldkey.
    """
    return write_raw_commitment(subtensor, wallet, netuid, commitment.encode())


def write_raw_commitment(subtensor, wallet, netuid: int, payload: str) -> tuple[bool, str]:
    """Publish an arbitrary payload into the hotkey's one commitment slot.

    A manifest commitment and an upload-grant request are the same on-chain
    write under different magic strings, and there is exactly one slot per
    hotkey, so they share this. Keeping one implementation is the point: the SDK
    exposes no ``set_commitment`` intent, the Commitments call has to be composed
    by hand, and a second hand-composed copy is a second thing to get wrong.
    """
    raw = payload.encode("utf-8")
    if len(raw) > MAX_RAW_FIELD_BYTES:
        return False, f"payload is {len(raw)} bytes, above the {MAX_RAW_FIELD_BYTES}-byte limit"

    from bittensor._generated import calls

    call = calls.Commitments.set_commitment(
        netuid=netuid,
        info={"fields": [[{f"Raw{len(raw)}": raw}]]},
    )
    try:
        result = subtensor.submit_call(call, wallet, signer="hotkey")
    except Exception as exc:  # noqa: BLE001, reported to the operator verbatim
        log.exception("set_commitment raised")
        return False, str(exc)

    if bool(getattr(result, "success", False)):
        return True, payload
    return False, str(getattr(result, "message", "") or "set_commitment failed")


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
