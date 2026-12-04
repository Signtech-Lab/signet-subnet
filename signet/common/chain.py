"""Chain access.

The subnet's on-chain surface is deliberately small: validators read the
metagraph and set weights. Miners write nothing here; they submit through the
owner's API (``signet.submission``), which reads their fee payments back from
chain events (the helpers at the bottom of this module).

Written against the bittensor v11 SDK, which reads through *namespaces*
(``subtensor.subnets.metagraph(...)``) and writes through *intents* submitted
via ``subtensor.execute(...)``.

``bittensor`` is imported lazily inside each function. It is a heavy import with
its own substrate stack, and the scoring and miner-preflight paths must stay
usable without it.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

log = logging.getLogger(__name__)

@dataclass(frozen=True)
class NeuronView:
    """One registered neuron, as this subnet needs to see it."""

    uid: int
    hotkey: str
    validator_permit: bool = False


@dataclass
class MetagraphView:
    """A snapshot of the subnet at a block."""

    netuid: int
    block: int
    owner_hotkey: str
    neurons: list[NeuronView]

    def hotkeys(self) -> list[str]:
        return [n.hotkey for n in self.neurons]

    def uid_of(self, hotkey: str) -> int | None:
        return next((n.uid for n in self.neurons if n.hotkey == hotkey), None)

    def owner_uid(self) -> int | None:
        """The UID the owner's hotkey holds now, or None.

        The burn share is sent to the round's ``burn_uid`` only when it is this UID:
        otherwise it would pay whoever registered into that slot.
        """
        return self.uid_of(self.owner_hotkey)


#: The Opentensor Foundation's own nodes, by network label: (fallbacks, archives).
#: The SDK's default pools add third-party nodes, which is fine for reading
#: one's own state but not for proving someone else's payment: a dishonest node
#: could answer with events that never happened.
OPENTENSOR_NODES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "finney": (("wss://lite.chain.opentensor.ai:443",), ("wss://archive.chain.opentensor.ai:443",)),
    "archive": ((), ("wss://archive.chain.opentensor.ai:443",)),
}


def connect(network: str = "finney", *, opentensor_only: bool = False):
    """Open a subtensor connection.

    ``opentensor_only`` keeps the connection on the network's own endpoint and
    the Opentensor nodes above, with no third-party fallback or archive node.
    A network given as a URL then has no fallback at all.
    """
    import bittensor as bt

    if not opentensor_only:
        return bt.Subtensor(network)
    fallbacks, archives = OPENTENSOR_NODES.get(network, ((), ()))
    return bt.Subtensor(network, fallback_endpoints=list(fallbacks),
                        archive_endpoints=list(archives))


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
    """Read the subnet's neurons and owner at the chain head.

    Stake is not read: nothing here needs it, and ``float()`` on the SDK's
    ``Balance`` raises (it is alpha-denominated, and ``.tao`` refuses alpha).
    """
    graph = subtensor.subnets.metagraph(netuid=netuid)
    neurons = [NeuronView(uid=int(n.uid), hotkey=str(n.hotkey),
                          validator_permit=bool(getattr(n, "validator_permit", False)))
               for n in graph.neurons]
    log.debug("netuid %s at block %s: %d neurons", netuid, graph.block, len(neurons))
    return MetagraphView(
        netuid=netuid,
        block=int(graph.block),
        owner_hotkey=str(getattr(graph, "owner_hotkey", "") or ""),
        neurons=neurons,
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


# ---------------------------------------------------------------------------
# Submissions through the owner's API
#
# The miner's CLI signs requests and pays the fee; the API checks signatures and
# reads the payment back from chain events. Both go through here so that the
# SDK's shape is known in one place, as everything above is.
# ---------------------------------------------------------------------------


class ChainCallFailed(RuntimeError):
    """The chain did not accept an extrinsic. Nothing it did took effect."""


class ChainCallOutcomeUnknown(RuntimeError):
    """An extrinsic was sent and may or may not have landed: the connection
    failed while waiting, or the answer could not be read. Whoever sent it must
    look on chain before sending another."""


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


#: How far ahead of the receiver's clock a request's nonce may be. The SDK's
#: default is 2 s, which refuses any sender whose clock runs a little fast.
ALLOWED_CLOCK_SKEW = 30.0


def verify_request(headers, body: bytes, *, method: str, path: str, receiver: str,
                   store, max_age: float = 60.0,
                   allowed_skew: float = ALLOWED_CLOCK_SKEW) -> str:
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
            expected_crypto_type=sr25519, max_age=max_age, allowed_skew=allowed_skew,
            nonce_store=store,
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


def fee_burn_call(*, netuid: int, hotkey: str, alpha_rao: int):
    """The call that pays a submission fee: burn ``alpha_rao`` of the signing
    coldkey's alpha staked on ``hotkey``; see ``signet.submission.payment``."""
    from bittensor._generated.calls import SubtensorModule

    return SubtensorModule.burn_alpha(hotkey=hotkey, amount=alpha_rao, netuid=netuid)


#: How many blocks a coldkey call stays valid after it is signed (its mortal
#: era). Passed explicitly rather than left to the SDK's default: a sender that
#: lost the answer knows the call landed within this many blocks or never will.
BURN_ERA_BLOCKS = 64


def submit_coldkey_call(subtensor, wallet, call) -> tuple[int, str, int]:
    """Sign with the coldkey, wait for finality; return (block, block hash, index).

    Submitted in the clear: an MEV-shielded carrier would put the call inside an
    encrypted wrapper, and the API finds a payment by its block and extrinsic
    index. ``shielded`` only exists on newer SDKs, and on those only account
    registration defaults to shielding, so it is passed when it exists.

    Raises ChainCallFailed when the chain refused or reverted the call (it had
    no effect), and ChainCallOutcomeUnknown when it may have landed and the
    answer was lost: the caller must look on chain before sending it again.
    """
    kwargs = {"signer": "coldkey", "wait_for_inclusion": True, "wait_for_finalization": True,
              "period": BURN_ERA_BLOCKS}
    try:
        if "shielded" in inspect.signature(subtensor.submit_call).parameters:
            kwargs["shielded"] = False
    except (TypeError, ValueError):
        pass
    try:
        result = subtensor.submit_call(call, wallet, **kwargs)
    except Exception as exc:  # noqa: BLE001, the call may have been broadcast before it failed
        raise ChainCallOutcomeUnknown(f"{type(exc).__name__}: {exc}"[:300]) from exc
    message = str(getattr(result, "error", None) or getattr(result, "message", "")
                  or "the extrinsic failed")
    data = getattr(result, "data", None)
    if not bool(getattr(result, "success", False)):
        # The SDK flags a submission whose fate it could not learn (the
        # connection dropped after broadcasting); anything else it reports as
        # failed was refused or reverted.
        if isinstance(data, dict) and data.get("submission_outcome_unknown"):
            raise ChainCallOutcomeUnknown(message)
        raise ChainCallFailed(message)
    extrinsic_id = str(getattr(result, "extrinsic_id", "") or "")
    block_hash = str(getattr(result, "block_hash", "") or "").lower()
    try:
        number, index = (int(part) for part in extrinsic_id.split("-"))
    except ValueError:
        raise ChainCallOutcomeUnknown(
            f"the extrinsic landed in block {block_hash or '?'} but its position could not be "
            f"read ({extrinsic_id!r})"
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
