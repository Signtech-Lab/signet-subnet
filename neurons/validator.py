"""The validator: sync each round, score it, set weights.

    signet validator run --netuid <n> --api-hotkey <ss58> \\
        --metricx-dir ./state/metricx --extractors-dir ./state/extractors

One loop, every ``--poll-seconds``:

1. **Sync** (``signet.evaldata.sync``). Write down the open round's published
   commitment; fetch each closed round's models and signed settings, and its
   clips once released. Every signature and hash is checked on the way in.
2. **Score** (``signet.evaluation.round``). The newest closed round with its
   models and clips is evaluated, and ``result.json`` is written beside it.
   Older rounds are not: weights follow the newest round, and the past-winner
   rule reads the list of earlier winners the API signs and sends with each
   round's models, not this validator's own results. So a validator back from
   downtime scores the newest round only, and one that cannot score a round
   recovers with the next. A void round is recorded as void. The reference
   validator (``--publish-results``) is the exception: every round's winner
   must reach that list, so it scores every missed round, oldest first, up to
   ``--catch-up`` rounds back.
3. **Weights.** The newest non-void result decides: its winner gets
   ``1 - burn_rate`` and the round's ``burn_uid`` the rest, or ``burn_uid`` all
   of it when no model won (and nothing at all unless ``burn_uid`` is the subnet
   owner's UID). Hotkeys are resolved against a fresh metagraph each time, so a
   winner that has deregistered is paid nothing. The vector is set as soon as
   the decision changes and again every ``--weights-interval`` blocks: the
   chain forgets a validator's weights after ``activity_cutoff`` blocks without
   one. A long evaluation re-sets them between models for the same reason.
   A decision older than the round before the newest closed one, with a round
   between that is not void, is stale: this validator missed a round the
   network scored, so it sets nothing rather than pay a replaced winner.

Files a scored round no longer needs (models, clips, features: tens of GB a
day) are deleted from rounds older than the newest result; the small records
(receipts, settings, results) stay.

With ``--publish-results`` (the owner's reference validator only; the API refuses
anyone else) each result's summary is posted to the API, which signs it and
serves it to validators that copy weights instead of scoring
(``signet validator copy``, ``signet.evaldata.decision``).

A void round (no evaluation data was released) decides nothing: the weights stay
as they were. A round this validator cannot evaluate as the network does
(``EvaluationError``: MetricX or an extractor file is not the pinned one, no
GPU, a disk failure) stops weight setting until it, or a newer round, is
evaluated; it is retried every ``--retry-seconds``. Setting the previous round's
weights instead would pay a winner the rest of the network has already replaced.

Nothing that goes wrong in one pass (the API or the chain unreachable, a
malformed answer, a full disk) ends the process: it is logged and the next pass
tries again.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

# Before anything can start CUDA: deterministic cuBLAS needs it set first.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet import __spec_version__  # noqa: E402
from signet.common import constants as C  # noqa: E402
from signet.common import http  # noqa: E402
from signet.common.logging import setup_logging  # noqa: E402
from signet.evaldata.bundle import EvalFormatError  # noqa: E402
from signet.evaldata.sync import RoundFiles, Sync, observe  # noqa: E402
from signet.evaluation.round import (  # noqa: E402
    RESULT_FILE,
    EvaluationError,
    RoundResult,
    write_result,
)
from signet.submission.client import ApiError  # noqa: E402

log = logging.getLogger("signet.validator")

#: Retry a round this validator could not evaluate after this long.
RETRY_SECONDS = 1800
#: Re-set unchanged weights after this many blocks (a tempo is 360).
WEIGHTS_INTERVAL_BLOCKS = 300
#: How many missed rounds the reference validator, back from downtime, evaluates.
CATCH_UP_ROUNDS = 7
#: A decision this many closed rounds behind, with a round between that is not
#: void, is stale: this validator sets nothing.
STALE_ROUNDS = 2
#: Per-round files deleted once a newer round has a result: the bulk of a round.
BULK_FILES = ("models", "bundle.tar", "eval", "features")


# ----------------------------------------------------------------------- chain


class Chain:
    """The three chain calls the loop makes, reconnecting after any failure.

    A round's evaluation can hold the loop for an hour, and a websocket idle
    that long is often gone, so the connection is opened lazily and dropped
    whenever a call fails.
    """

    def __init__(self, network: str, netuid: int, wallet):
        self.network, self.netuid, self.wallet = network, netuid, wallet
        self._subtensor = None

    def _connected(self):
        from signet.common.chain import connect

        if self._subtensor is None:
            self._subtensor = connect(self.network)
        return self._subtensor

    def _call(self, fn: Callable):
        try:
            return fn(self._connected())
        except Exception:
            self._subtensor = None
            raise

    def block(self) -> int:
        from signet.common.chain import current_block

        return self._call(current_block)

    def metagraph(self):
        from signet.common.chain import fetch_metagraph

        return self._call(lambda s: fetch_metagraph(s, self.netuid))

    def set_weights(self, uids: list[int], weights: list[float]) -> tuple[bool, str]:
        from signet.common.chain import submit_weights

        return self._call(lambda s: submit_weights(s, self.wallet, self.netuid, uids, weights,
                                                   version_key=__spec_version__))


# ----------------------------------------------------------------------- rounds


def round_ids(state: Path) -> list[int]:
    """Every round directory under ``state``, ascending."""
    rounds = state / "rounds"
    if not rounds.is_dir():
        return []
    return sorted(int(p.name) for p in rounds.iterdir() if p.is_dir() and p.name.isdigit())


def has_result(state: Path, round_id: int) -> bool:
    return read_result(RoundFiles(state, round_id)) is not None


def read_result(files: RoundFiles) -> dict | None:
    """The round's result, or None. An unreadable one is moved aside (so it is
    neither counted as scored nor read again) and the round is evaluated again."""
    path = files.dir / RESULT_FILE
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("not a JSON object")
        return doc
    except (OSError, ValueError) as exc:
        aside = path.with_name(f"{RESULT_FILE}.unreadable-{int(time.time())}")
        try:
            path.replace(aside)
        except OSError:
            aside = path
        log.error("round %s: %s is unreadable (%s); moved to %s and the round will be "
                  "evaluated again", files.round_id, path, exc, aside.name)
        return None


#: Beside result.json once its summary is on the API: {"result_sha256", "version"}.
PUBLISHED_FILE = "published.json"


def _read_marker(path: Path) -> str | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("result_sha256")
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


@dataclass(frozen=True)
class Decision:
    """What the weights follow: one round's outcome."""

    round_id: int
    winner: str | None
    burn_rate: float
    burn_uid: int = C.BURN_UID

    def vector(self, metagraph) -> dict[int, float]:
        uid_of = {n.hotkey: n.uid for n in metagraph.neurons}
        result = RoundResult(self.round_id, False, self.winner, [], "", 0.0, {},
                             burn_rate=self.burn_rate, burn_uid=self.burn_uid)
        return result.weights(uid_of, owner_uid=metagraph.owner_uid())


def newest_decision(state: Path) -> Decision | None:
    """The newest non-void result's winner and burn rate."""
    for round_id in reversed(round_ids(state)):
        doc = read_result(RoundFiles(state, round_id))
        if doc is None or doc.get("void"):
            continue
        return Decision(round_id, doc.get("winner"), float(doc.get("burn_rate", C.BURN_RATE)),
                        int(doc.get("burn_uid", C.BURN_UID)))
    return None


def _void(state: Path, round_id: int) -> bool:
    files = RoundFiles(state, round_id)
    doc = read_result(files)
    if doc is not None:
        return bool(doc.get("void"))
    try:
        return bool(files.status().get("void"))
    except (OSError, ValueError):
        return False


def missed_rounds(state: Path, decision: Decision, closed: int | None) -> list[int]:
    """Rounds the network has scored by now that ``decision`` predates and that are
    not void: non-empty means the decision is stale. The newest closed round is
    not one of them; it is scored only once its data is released."""
    if closed is None or closed - decision.round_id < STALE_ROUNDS:
        return []
    return [r for r in range(decision.round_id + 1, closed) if not _void(state, r)]


def prune(state: Path, before: int) -> None:
    """Delete the bulk files of every round older than ``before``."""
    import shutil

    for round_id in round_ids(state):
        if round_id >= before:
            break
        files = RoundFiles(state, round_id)
        directory = files.dir
        deleted = False
        for name in BULK_FILES:
            target = directory / name
            try:
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
                else:
                    continue
            except OSError as exc:
                log.warning("round %s: could not delete %s: %s", round_id, target, exc)
                continue
            deleted = True
            log.info("round %s: deleted %s", round_id, name)
        if deleted:
            # Not synced any more: `signet validator sync --round N` fetches it
            # again if anyone wants to score it by hand.
            try:
                files.update(models=None, eval=None)
            except (OSError, ValueError) as exc:
                log.warning("round %s: could not update status.json: %s", round_id, exc)


LastSet = tuple[Decision, int, dict[int, float]]


def apply_decision(chain: Chain, decision: Decision, last_set: LastSet | None, *,
                   interval: int) -> LastSet | None:
    """Set ``decision``'s weights unless the chain already has them from under
    ``interval`` blocks ago. Returns what the chain now holds from us."""
    block = chain.block()
    if last_set is not None:
        last_decision, last_block, _ = last_set
        if last_decision == decision and block - last_block < interval:
            return last_set
    metagraph = chain.metagraph()
    try:
        vector = decision.vector(metagraph)
    except EvaluationError as exc:
        log.error("round %s: %s", decision.round_id, exc)
        return last_set
    uids = sorted(vector)
    weights = [vector[u] for u in uids]
    ok, message = chain.set_weights(uids, weights)
    if ok:
        log.info("weights set at block %s from round %s: %s", block, decision.round_id,
                 ", ".join(f"uid {u}: {w:g}" for u, w in zip(uids, weights, strict=True)))
        return decision, block, vector
    if message == "rate limited":
        log.info("weights rate limited; trying again next pass")
    else:
        log.error("setting weights failed: %s", message)
    return last_set


# ----------------------------------------------------------------------- loop


#: ``evaluate(files, heartbeat=...)``: scores one synced round, calling
#: ``heartbeat`` between models.
Evaluate = Callable[..., RoundResult]
Publish = Callable[[int, dict], dict]


@dataclass
class Validator:
    sync: Sync
    chain: Chain
    evaluate: Evaluate
    catch_up: int = CATCH_UP_ROUNDS
    retry_seconds: float = RETRY_SECONDS
    weights_interval: int = WEIGHTS_INTERVAL_BLOCKS
    clock: Callable[[], float] = time.monotonic
    #: Round -> when its evaluation last failed here (monotonic seconds).
    failed: dict[int, float] = field(default_factory=dict)
    #: (decision, block, vector) of the last weights the chain accepted.
    last_set: LastSet | None = None
    #: Posts a round's summary to the API (``--publish-results``), or None.
    publish: Publish | None = None
    #: Round -> when publishing its summary last failed (monotonic seconds).
    publish_failed: dict[int, float] = field(default_factory=dict)
    #: The newest closed round, as of the last pass that could read it.
    closed: int | None = None

    @property
    def state(self) -> Path:
        return self.sync.state

    @property
    def every_round(self) -> bool:
        """Score every missed round, not only the newest: the reference validator,
        whose results are every round's record of its winner."""
        return self.publish is not None

    def _newest_result(self) -> int:
        """The newest round with a non-void result here, or 0."""
        decision = newest_decision(self.state)
        return decision.round_id if decision else 0

    # ------------------------------------------------------------------ sync

    def sync_rounds(self) -> int | None:
        """Fetch what is due for every round worth scoring; return the newest closed one."""
        current = observe(self.sync.api, self.sync.commitments)
        closed = int(current["round_id"]) - 1
        if closed < 1:
            return None
        newest = self._newest_result()
        # Starting fresh: the newest closed round only (each round is every
        # model's download). Resuming: the two newest closed rounds (the newest
        # is not released for a while after it closes), or for the reference
        # validator every round since its last result, within --catch-up.
        back = self.catch_up if self.every_round else 2
        start = max(closed - back + 1, newest + 1) if newest else closed
        for round_id in range(start, closed + 1):
            try:
                self.sync.fetch_round(round_id)
            except (ApiError, EvalFormatError, http.FetchError) as exc:
                level = logging.WARNING if round_id == closed else logging.INFO
                log.log(level, "round %s: sync: %s: %s", round_id, type(exc).__name__, exc)
        return closed

    # ----------------------------------------------------------------- score

    def pending(self, closed: int | None) -> list[int]:
        """Rounds to evaluate now, newer than the newest result, oldest first.

        Every synced or void one for the reference validator. For any other, the
        newest synced round and the void rounds after it: an older round would
        only decide weights the network has already moved on from.
        """
        newest = self._newest_result()
        ready = []
        for round_id in round_ids(self.state):
            if round_id <= newest or (closed is not None and round_id > closed) \
                    or has_result(self.state, round_id):
                continue
            try:
                status = RoundFiles(self.state, round_id).status()
            except (OSError, ValueError) as exc:
                log.error("round %s: status.json is unreadable: %s", round_id, exc)
                continue
            if status.get("void"):
                ready.append(round_id)
            elif status.get("models") and status.get("eval"):
                if not self.every_round:
                    ready = [r for r in ready if r > round_id]   # only voids after it stay
                ready.append(round_id)
        return sorted(ready)

    def blocked(self, closed: int | None) -> int | None:
        """The newest round whose evaluation failed here, if nothing newer was decided."""
        newest = newest_decision(self.state)
        if newest is not None:
            for old in [r for r in self.failed if r <= newest.round_id]:
                del self.failed[old]
        for round_id in sorted(self.failed, reverse=True):
            newer = newest is None or round_id > newest.round_id
            if newer and (closed is None or round_id <= closed):
                return round_id
        return None

    def score(self, closed: int | None) -> None:
        """Evaluate what is pending. A round that fails is retried after
        ``retry_seconds``; meanwhile a newer round (or, for the reference
        validator, a later one) is still evaluated."""
        for round_id in self.pending(closed):
            last_failure = self.failed.get(round_id)
            if last_failure is not None and self.clock() - last_failure < self.retry_seconds:
                continue
            files = RoundFiles(self.state, round_id)
            try:
                result = self.evaluate(files, heartbeat=self.keepalive)
            except EvaluationError as exc:
                self.failed[round_id] = self.clock()
                log.error("round %s: cannot evaluate it as the network does, so no weights "
                          "until it or a newer round is (retry in %ds): %s", round_id,
                          self.retry_seconds, exc)
                continue
            except Exception:  # noqa: BLE001 - one bad round must not end the loop
                self.failed[round_id] = self.clock()
                log.exception("round %s: evaluation crashed; no weights until it or a newer "
                              "round succeeds", round_id)
                continue
            path = write_result(files, result)
            self.failed.pop(round_id, None)
            log.info("round %s: %s (%s)", round_id,
                     "void" if result.void else f"winner {result.winner or 'none'}", path)
            if self.every_round and not result.void:
                skipped = [r for r in self.failed if r < round_id]
                if skipped:
                    log.error("rounds %s were not evaluated and will not be published: their "
                              "winners are missing from the past-winner list until they are "
                              "(signet validator score --round N)", skipped)
        prune(self.state, self._newest_result())

    def keepalive(self) -> None:
        """Called between models of a long evaluation: re-set the weights the chain
        has from this validator before they age out. Never raises."""
        if self.last_set is None:
            return
        decision = self.last_set[0]
        if missed_rounds(self.state, decision, self.closed):
            return
        try:
            self.last_set = apply_decision(self.chain, decision, self.last_set,
                                           interval=self.weights_interval)
        except Exception as exc:  # noqa: BLE001 - the evaluation must go on
            log.warning("keeping weights alive: %s: %s", type(exc).__name__, exc)

    # ---------------------------------------------------------------- weights

    def set_weights(self, closed: int | None) -> None:
        if (stuck := self.blocked(closed)) is not None:
            log.warning("round %s could not be evaluated here; setting no weights", stuck)
            return
        decision = newest_decision(self.state)
        if decision is None:
            log.info("no round evaluated yet; no weights to set")
            return
        if missed := missed_rounds(self.state, decision, closed):
            log.error("the newest result here is round %s, but round(s) %s were neither "
                      "evaluated here nor void; setting no weights rather than pay a winner "
                      "the network has replaced", decision.round_id, missed)
            return
        self.last_set = apply_decision(self.chain, decision, self.last_set,
                                       interval=self.weights_interval)

    # ---------------------------------------------------------------- publish

    def publish_results(self) -> None:
        """Post every recent non-void result the API does not have yet, oldest first."""
        if self.publish is None:
            return
        from signet.evaldata.decision import DecisionError, summary_from_result

        recent = round_ids(self.state)[-2 * self.catch_up:]
        scored = [r for r in recent if has_result(self.state, r)]
        for round_id in scored[-self.catch_up:]:
            files = RoundFiles(self.state, round_id)
            marker = files.dir / PUBLISHED_FILE
            try:
                raw = (files.dir / RESULT_FILE).read_bytes()
                doc = json.loads(raw)
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("round %s: cannot read the result to publish: %s", round_id, exc)
                continue
            if doc.get("void"):
                continue
            try:
                summary = summary_from_result(doc, raw)
            except (DecisionError, KeyError, TypeError, ValueError) as exc:
                log.error("round %s: the result cannot be published: %s", round_id, exc)
                continue
            if _read_marker(marker) == summary["result_sha256"]:
                continue
            last_failure = self.publish_failed.get(round_id)
            if last_failure is not None and self.clock() - last_failure < self.retry_seconds:
                continue
            try:
                answer = self.publish(round_id, summary)
            except (ApiError, http.FetchError, OSError) as exc:
                self.publish_failed[round_id] = self.clock()
                log.warning("round %s: publishing the result failed (retry in %ds): %s",
                            round_id, self.retry_seconds, exc)
                continue
            self.publish_failed.pop(round_id, None)
            marker.write_text(json.dumps({"result_sha256": summary["result_sha256"],
                                          "version": answer.get("version")}), encoding="utf-8")
            log.info("round %s: result published as decision version %s", round_id,
                     answer.get("version"))

    # ------------------------------------------------------------------- loop

    def tick(self) -> None:
        """One pass. Each stage's failure is logged and the next stage still runs."""
        closed = None
        try:
            closed = self.sync_rounds()
        except (ApiError, EvalFormatError, http.FetchError, OSError) as exc:
            log.warning("sync: %s: %s", type(exc).__name__, exc)
        except Exception:  # noqa: BLE001 - a malformed answer must not end the loop
            log.exception("sync failed")
        if closed is not None:
            self.closed = closed
        for stage, run in (("scoring", lambda: self.score(closed)),
                           ("weights", lambda: self.set_weights(self.closed)),
                           ("publishing", self.publish_results)):
            try:
                run()
            except (ApiError, http.FetchError, OSError, ConnectionError) as exc:
                log.warning("%s: %s: %s", stage, type(exc).__name__, exc)
            except Exception:  # noqa: BLE001 - try again next pass
                log.exception("%s failed", stage)

    def run(self, *, poll_seconds: int, sleep=time.sleep,
            stop: Callable[[], bool] = lambda: False) -> None:
        while not stop():
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - the loop outlives any one pass
                log.exception("validator pass failed")
            sleep(poll_seconds)


# ------------------------------------------------------------------- copying

@dataclass
class Copier:
    """A validator that sets the reference validator's decisions instead of scoring.

    Every pass it fetches the newest decision the API serves, checks the API
    hotkey's signature, and sets the same weights a scoring validator would. If
    the API cannot be reached, the last verified decision keeps being re-set, so
    the validator does not fall past the chain's activity cutoff.
    """

    api: object
    chain: Chain
    api_hotkey: str
    weights_interval: int = WEIGHTS_INTERVAL_BLOCKS
    decision: Decision | None = None
    version: int | None = None
    last_set: LastSet | None = None

    def fetch(self) -> None:
        from signet.evaldata.decision import DecisionError, check_decision, summary_burn_uid

        try:
            doc = self.api.latest_decision()
        except ApiError as exc:
            if exc.code == "no_decision":
                log.info("no round decision published yet")
                return
            raise
        try:
            body = check_decision(doc, self.api_hotkey)
        except DecisionError as exc:
            log.error("refusing the published decision: %s", exc)
            return
        summary = body["summary"]
        decision = Decision(body["round_id"], summary["winner"], float(summary["burn_rate"]),
                            summary_burn_uid(summary))
        if (decision, body["version"]) != (self.decision, self.version):
            log.info("round %s decision version %s: winner %s, burn rate %g to uid %s",
                     decision.round_id, body["version"], decision.winner or "none",
                     decision.burn_rate, decision.burn_uid)
        self.decision, self.version = decision, body["version"]
        try:
            closed = int(self.api.round_current()["round_id"]) - 1
        except (ApiError, http.FetchError, KeyError, TypeError, ValueError):
            return
        if closed - decision.round_id >= STALE_ROUNDS:
            log.warning("the newest decision is round %s but round %s has closed; the "
                        "reference validator has not published since", decision.round_id, closed)

    def tick(self) -> None:
        try:
            self.fetch()
        except (ApiError, http.FetchError, OSError) as exc:
            log.warning("fetching the decision failed: %s: %s", type(exc).__name__, exc)
        except Exception:  # noqa: BLE001 - a malformed answer must not end the loop
            log.exception("fetching the decision failed")
        if self.decision is None:
            return
        try:
            self.last_set = apply_decision(self.chain, self.decision, self.last_set,
                                           interval=self.weights_interval)
        except Exception as exc:  # noqa: BLE001 - the chain was unreachable; try next pass
            log.warning("weights: %s: %s", type(exc).__name__, exc)

    def run(self, *, poll_seconds: int, sleep=time.sleep,
            stop: Callable[[], bool] = lambda: False) -> None:
        while not stop():
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - the loop outlives any one pass
                log.exception("copier pass failed")
            sleep(poll_seconds)


def copy_main(argv: list[str] | None = None) -> int:
    """``signet validator copy``: set the reference validator's decisions."""
    from signet.evaldata.sync import ValidatorApi
    from signet.submission.cli_common import add_api_arguments, add_wallet_arguments

    parser = argparse.ArgumentParser(
        description="Set weights from the round decisions the owner's API publishes, "
                    "without scoring rounds yourself.")
    parser.add_argument("--netuid", type=int,
                        default=int(os.environ["SIGNET_NETUID"]) if os.environ.get("SIGNET_NETUID")
                        else None)
    parser.add_argument("--network", default=os.environ.get("SIGNET_NETWORK", "finney"))
    parser.add_argument("--poll-seconds", type=int, default=120)
    parser.add_argument("--weights-interval", type=int, default=WEIGHTS_INTERVAL_BLOCKS,
                        help=f"blocks between re-setting unchanged weights "
                             f"(default {WEIGHTS_INTERVAL_BLOCKS})")
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    parser.add_argument("--log-level", default=os.environ.get("SIGNET_LOG_LEVEL", "INFO"))
    add_wallet_arguments(parser)
    add_api_arguments(parser)
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    if args.netuid is None:
        raise SystemExit("pass --netuid (or SIGNET_NETUID)")
    if not args.api_hotkey:
        raise SystemExit("pass --api-hotkey (or SIGNET_API_HOTKEY): every decision is checked "
                         "against it, so it must come from you, not from the API")
    if args.weights_interval < 1:
        raise SystemExit("--weights-interval must be at least 1")

    from signet.common import chain

    wallet = chain.load_wallet(args.wallet_name, args.wallet_hotkey, args.wallet_path)
    log.info("signet weight copier, spec version %d, netuid %d, hotkey %s", __spec_version__,
             args.netuid, wallet.hotkey.ss58_address)
    with ValidatorApi(args.api_url, signer=wallet.hotkey, api_hotkey=args.api_hotkey) as api:
        copier = Copier(api=api, chain=Chain(args.network, args.netuid, wallet),
                        api_hotkey=args.api_hotkey, weights_interval=args.weights_interval)
        if args.once:
            copier.tick()
        else:
            copier.run(poll_seconds=args.poll_seconds)
    return 0


# ------------------------------------------------------------------- startup


def current_metricx_pins(api_url: str) -> dict[str, str] | None:
    """The MetricX pins of the settings in force now, or None if the API is unreachable.

    Only a startup check reads this unsigned copy; every round is scored against
    the pins in its own signed settings.
    """
    from signet.submission.client import ApiClient

    try:
        with ApiClient(api_url, timeout=20.0) as api:
            current = api.settings().get("current") or {}
    except Exception as exc:  # noqa: BLE001 - any failure only skips a startup check
        log.warning("could not read the current settings (%s: %s); MetricX is checked "
                    "against each round's settings instead", type(exc).__name__, exc)
        return None
    pins = (current.get("settings") or {}).get("metricx_files_sha256")
    return dict(pins) if isinstance(pins, dict) else None


def preflight(*, metricx_dir: Path, extractors_dir: Path, device: str | None,
              metricx_pins: dict[str, str] | None = None) -> list[str]:
    """Everything that would make every round abstain, found before the first one.

    ``metricx_pins`` are the pins of the settings in force now; None skips the
    MetricX check (the API could not be read), and each round checks its own.
    """
    problems = []
    from signet.evaluation.metricx import MetricXError, check_pins

    if metricx_pins is not None:
        try:
            check_pins(metricx_dir, metricx_pins)
        except MetricXError as exc:
            problems.append(f"MetricX: {exc}")
    from signet.features.assets import AssetError, check

    try:
        check(extractors_dir)
    except AssetError as exc:
        problems.append(f"extractors: {exc}")
    else:
        from signet.features import assets
        from signet.features.landmarks import Landmarkers

        try:
            Landmarkers(extractors_dir / assets.POSE_MODEL, extractors_dir / assets.HAND_MODEL,
                        extractors_dir / assets.FACE_MODEL).close()
        except Exception as exc:  # noqa: BLE001 - whatever MediaPipe raises, the cause is the host
            problems.append(f"MediaPipe cannot start ({type(exc).__name__}: {exc}); on "
                            "Debian/Ubuntu: apt install libegl1 libgles2")
    if (device or "cuda").startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            problems.append("no CUDA GPU: validators score on a GPU (MetricX-24 XXL and the "
                            "models); --device cpu only for testing, and it will not match "
                            "other validators")
    return problems


def evaluator(*, metricx_dir: Path, device: str | None) -> Evaluate:
    def metricx_check(policy):
        from signet.evaluation.metricx import check_pins

        check_pins(metricx_dir, policy.metricx_files_sha256)

    def metricx(policy):
        from signet.evaluation.metricx import MetricX

        # The files were checked against the round's pins before the first model ran.
        return MetricX.load(metricx_dir, device=device, verify=False,
                            max_input_tokens=policy.metricx_max_input_tokens)

    def evaluate(files: RoundFiles, heartbeat: Callable[[], None] | None = None) -> RoundResult:
        from signet.evaluation.round import evaluate_round

        return evaluate_round(files, metricx_loader=metricx, metricx_check=metricx_check,
                              heartbeat=heartbeat)

    return evaluate


def main(argv: list[str] | None = None) -> int:
    from signet.evaldata.sync import ValidatorApi
    from signet.submission.cli_common import add_api_arguments, add_wallet_arguments

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--netuid", type=int,
                        default=int(os.environ["SIGNET_NETUID"]) if os.environ.get("SIGNET_NETUID")
                        else None)
    parser.add_argument("--network", default=os.environ.get("SIGNET_NETWORK", "finney"))
    parser.add_argument("--state-dir", type=Path, default=Path("./state/eval"),
                        help="where rounds are synced and scored (default ./state/eval)")
    parser.add_argument("--metricx-dir", type=Path, default=Path("./state/metricx"),
                        help="the converted MetricX (`signet validator metricx`)")
    parser.add_argument("--extractors-dir", type=Path, default=Path("./state/extractors"),
                        help="the feature extractor files (`signet validator extractors`)")
    parser.add_argument("--device", default=None,
                        help="cuda (default). Anything else will not match other validators")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--weights-interval", type=int, default=WEIGHTS_INTERVAL_BLOCKS,
                        help=f"blocks between re-setting unchanged weights "
                             f"(default {WEIGHTS_INTERVAL_BLOCKS})")
    parser.add_argument("--retry-seconds", type=int, default=RETRY_SECONDS,
                        help="wait before evaluating a failed round again")
    parser.add_argument("--catch-up", type=int, default=CATCH_UP_ROUNDS,
                        help=f"with --publish-results: after downtime, evaluate up to this "
                             f"many missed rounds (default {CATCH_UP_ROUNDS}), so each one's "
                             "winner reaches the past-winner list. Other validators score "
                             "the newest round only")
    parser.add_argument("--publish-results", action="store_true",
                        help="post each round's summary to the API for validators that copy "
                             "weights (the owner's reference validator only)")
    parser.add_argument("--once", action="store_true", help="one pass, then exit")
    parser.add_argument("--log-level", default=os.environ.get("SIGNET_LOG_LEVEL", "INFO"))
    add_wallet_arguments(parser)
    add_api_arguments(parser)
    args = parser.parse_args(argv)
    setup_logging(args.log_level)

    if args.netuid is None:
        raise SystemExit("pass --netuid (or SIGNET_NETUID)")
    if not args.api_hotkey:
        raise SystemExit("pass --api-hotkey (or SIGNET_API_HOTKEY): every signature is checked "
                         "against it, so it must come from you, not from the API")
    if args.weights_interval < 1 or args.catch_up < 1:
        raise SystemExit("--weights-interval and --catch-up must be at least 1")
    os.environ["SIGNET_EXTRACTORS_DIR"] = str(args.extractors_dir)
    if args.device:
        os.environ["SIGNET_DEVICE"] = args.device

    if problems := preflight(metricx_dir=args.metricx_dir, extractors_dir=args.extractors_dir,
                             device=args.device,
                             metricx_pins=current_metricx_pins(args.api_url)):
        for problem in problems:
            log.error("%s", problem)
        raise SystemExit("this validator would abstain from every round; fix the above first")

    from signet.common import chain

    wallet = chain.load_wallet(args.wallet_name, args.wallet_hotkey, args.wallet_path)
    log.info("signet validator, spec version %d, netuid %d, hotkey %s", __spec_version__,
             args.netuid, wallet.hotkey.ss58_address)
    with ValidatorApi(args.api_url, signer=wallet.hotkey, api_hotkey=args.api_hotkey) as api:
        validator = Validator(
            sync=Sync(api=api, state=args.state_dir),
            chain=Chain(args.network, args.netuid, wallet),
            evaluate=evaluator(metricx_dir=args.metricx_dir, device=args.device),
            catch_up=args.catch_up, retry_seconds=args.retry_seconds,
            weights_interval=args.weights_interval,
            publish=api.publish_result if args.publish_results else None)
        if args.once:
            validator.tick()
        else:
            validator.run(poll_seconds=args.poll_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
