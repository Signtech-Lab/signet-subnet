"""The validator neuron.

Signet validators do the work themselves. There is no central evaluation engine
and no trusted operator to relay from: a validator freezes the commitments,
draws clips from its own copy of the private corpus, fetches and verifies each
artifact, executes it with networking disabled, scores it, and sets weights.

That is a deliberate cost. It means a validator needs a GPU and a copy of the
held-out data rather than a small VPS. What it buys is that no party has to be
trusted for the subnet's central claim (that models are scored on data they
have never seen) to hold.

A round that cannot be run honestly is abstained from rather than guessed at. A
validator that cannot reach the chain, cannot draw a legal round from its
corpus, or cannot isolate a submission sets no weights that round.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from signet import __spec_version__
from signet.audit import bundle as audit_bundle
from signet.audit import incident as audit_incident
from signet.common import constants as C
from signet.common.chain import (
    ChainUnavailable,
    MetagraphView,
    connect,
    current_block,
    fetch_metagraph,
    load_wallet,
    resolve_weight_vector,
    submit_weights,
)
from signet.common.config import add_arguments, build_config
from signet.common.logging import setup_logging
from signet.common.schemas import Manifest, SchemaError
from signet.holdout.corpus import Corpus, CorpusError
from signet.validator.executor import SandboxExecutor, SandboxUnavailable
from signet.validator.fetch import FetchError
from signet.validator.round import RoundRunner


class InfrastructureError(RuntimeError):
    """A validator-side failure. The round is abstained from, never scored short."""


log = logging.getLogger("signet.validator")


def fetch_manifest(uri: str, digest: str) -> Manifest:
    """Retrieve a manifest and check it against its committed digest.

    The digest is the binding, not the URI. A document that does not hash to
    what was committed is treated as absent: the miner moved it after
    committing, which is exactly what committing a digest exists to detect.
    """
    import httpx

    from signet.common.hashing import manifest_digest

    if uri.startswith("hf:"):
        from huggingface_hub import hf_hub_download

        rest = uri[3:]
        path_part, _, revision = rest.partition("@")
        owner, repo, filename = path_part.split("/", 2)
        local = hf_hub_download(
            repo_id=f"{owner}/{repo}", filename=filename, revision=revision or None
        )
        raw = Path(local).read_text(encoding="utf-8")
    elif uri.startswith("r2:"):
        # `r2:<bucket>/<key>` is accepted on chain, so it has to resolve here.
        # Without this branch a miner could commit a well-formed pointer that
        # passes every check and then fails at fetch: an accepted submission
        # the network cannot read, charged to the miner as a missing manifest.
        from signet.common import constants as C

        rest = uri[3:]
        bucket, _, key = rest.partition("/")
        if bucket != C.SUBMISSION_BUCKET or not key:
            raise ValueError(f"unsupported manifest uri: {uri}")
        url = f"{C.SUBMISSION_BASE_URL}/{key}"
        raw = httpx.get(url, timeout=60.0, follow_redirects=True).raise_for_status().text
    elif uri.startswith("https://"):
        raw = httpx.get(uri, timeout=60.0, follow_redirects=True).raise_for_status().text
    else:
        raise ValueError(f"unsupported manifest uri: {uri}")

    manifest = Manifest.from_json(raw)
    actual = manifest_digest(manifest)
    if actual != digest:
        raise ValueError(f"manifest digest {actual} != committed {digest}")
    return manifest


def collect_manifests(metagraph: MetagraphView) -> dict[str, Manifest]:
    """Every well-formed submission at round freeze.

    Commitments arrive inline on the metagraph, so this makes no further chain
    calls: only the off-chain manifest fetches.
    """
    manifests: dict[str, Manifest] = {}
    for record in metagraph.submissions:
        hotkey = record.hotkey
        try:
            manifest = fetch_manifest(record.commitment.uri, record.commitment.digest)
        except SchemaError as exc:
            log.info("%s: malformed manifest (%s)", hotkey, exc.code)
            continue
        except FetchError as exc:
            log.info("%s: manifest unavailable (%s)", hotkey, exc)
            continue
        except Exception as exc:
            # A failure on this side (DNS, disk, a library) is not the
            # miner's, and dropping them from the round would charge them for it.
            raise InfrastructureError(
                f"fetching {hotkey}'s manifest failed: {type(exc).__name__}: {exc}"
            ) from exc

        # Bind the submission to the identity that committed it. Without this a
        # miner could commit the digest of a competitor's published manifest and
        # be scored on their model: the digest would verify, because the
        # document is genuine; it is simply not theirs.
        if manifest.hotkey != hotkey:
            log.warning(
                "%s: manifest declares hotkey %s; refusing to score another "
                "neuron's submission", hotkey, manifest.hotkey,
            )
            continue

        manifests[hotkey] = manifest
    return manifests


def publish_record(records_dir: Path, result, manifests: dict | None = None) -> Path:
    """Write the round's scoring record and its audit bundle.

    Every per-metric score and every rejection with its cause. The held-out
    clips and references are never written here (they rotate back into the pool
    and publishing them would end their usefulness) and neither are the
    submissions' translations of them, which would leak those references a clip
    at a time.

    The bundle is written beside the record, always, rather than on request. An
    audit artifact produced only when someone asks is an audit artifact nobody
    can check the day it mattered, and one that is never exercised is one that
    quietly stops working.
    """
    records_dir.mkdir(parents=True, exist_ok=True)
    record = result.to_dict()
    path = records_dir / f"round_{result.round_id:06d}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")

    bundle = audit_bundle.build(record, manifests=manifests)
    bundle_path = records_dir / f"round_{result.round_id:06d}.bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True), encoding="utf-8")
    # Verified here so a bundle that does not check out is caught by the party
    # that made it, rather than by the miner it shortchanged.
    if problems := audit_bundle.verify(bundle):
        log.error("round %d bundle does not verify: %s", result.round_id, "; ".join(problems))
    else:
        log.info("round %d bundle %s", result.round_id, bundle["root"])
    return path


def publish_incident(records_dir: Path, round_id: int, category: str, detail: str,
                     *, hotkeys: list[str] | None = None,
                     scoring_environment: dict | None = None) -> Path:
    """Record why a round paid nobody, where its bundle would have been.

    Written for every abstention, including the ones that are obviously the
    validator's own fault. An operator who publishes incidents only when the
    cause is flattering has produced a record that cannot be read for a pattern,
    which is the only thing it is for.
    """
    incident = audit_incident.build(
        round_id, category, detail,
        hotkeys_in_flight=hotkeys, scoring_environment=scoring_environment,
    )
    records_dir.mkdir(parents=True, exist_ok=True)
    path = records_dir / f"round_{round_id:06d}.incident.json"
    path.write_text(json.dumps(incident, indent=2, sort_keys=True), encoding="utf-8")
    if problems := audit_incident.verify(incident):
        log.error("round %d incident does not verify: %s", round_id, "; ".join(problems))
    else:
        log.warning("round %d abstained (%s); incident %s", round_id, category, incident["root"])
    return path


def record_abstention(records_dir: Path, round_id: int, category: str, detail: str) -> None:
    """File the incident for an abstention taken in the round loop.

    Two things this does that the call sites should not each have to.

    A round the validator never managed to number has nothing to file under:
    `current_block` failing leaves `round_id` at -1, and an incident named for
    round -1 is a worse record than none, because it collides with the next one
    and sorts before every real round. The failure is logged and no file is
    written.

    And publishing is not allowed to take the loop down. This runs inside an
    exception handler, so an incident that cannot be written (a full disk, a
    read-only records directory) would otherwise replace a recoverable
    abstention with a crash, and the validator would stop scoring rounds it could
    have scored.
    """
    if round_id < 0:
        log.error(
            "not publishing an incident: the round could not be numbered, so "
            "there is nothing to file it under (%s: %s)", category, detail,
        )
        return
    try:
        publish_incident(records_dir, round_id, category, detail)
    except Exception:
        log.exception("could not publish the incident for round %d", round_id)


def run_once(config, subtensor, wallet, corpus: Corpus, executor: SandboxExecutor,
             round_id: int, previous_leader: str | None) -> str | None:
    metagraph = fetch_metagraph(subtensor, config.netuid)
    log.info("round %d frozen at block %d, %d neurons",
             round_id, metagraph.block, len(metagraph.neurons))

    manifests = collect_manifests(metagraph)
    if not manifests:
        log.warning("no valid submissions this round; setting no weights")
        return previous_leader

    runner = RoundRunner(
        corpus=corpus,
        executor=executor,
        workdir=config.workdir,
        clips_root=config.clips_root,
        with_bleurt=not config.skip_bleurt,
    )
    # Commitment order decides which of two identical models keeps its rank.
    # Without it the tie falls to hotkey, which a copier could grind for.
    commitment_blocks = {r.hotkey: r.block for r in metagraph.submissions}
    result = runner.run(round_id, manifests, previous_leader, commitment_blocks)

    scored = [s for s in result.scores if not s.rejected]
    log.info("round %d: %d submissions, %d scored, %d rejected",
             round_id, len(result.scores), len(scored), len(result.scores) - len(scored))
    for s in sorted(scored, key=lambda s: s.s_total, reverse=True)[:10]:
        log.info("  %-48s S=%.4f  G_canary=%.1fx", s.hotkey, s.s_total,
                 s.grounding_ratio_canary)

    if config.skip_bleurt:
        # Half of S_translation is missing, so these are not the network's
        # scores: publishing them as a round record would put figures nobody
        # can reproduce into the public history, and the leader chosen from
        # them would have to be beaten under the bootstrap next round.
        result.abstained = True
        result.abstain_reason = "BLEURT was skipped; these are not the network's scores"

    if result.abstained:
        log.error("abstaining from round %d: %s", round_id, result.abstain_reason)
        publish_incident(
            config.records_dir, round_id, "scoring", result.abstain_reason,
            hotkeys=sorted(manifests), scoring_environment=result.scoring_environment,
        )
        corpus.save_history(config.corpus_history)
        return previous_leader

    record = publish_record(config.records_dir, result, manifests)
    log.info("record written to %s", record)

    corpus.save_history(config.corpus_history)

    uids, values = resolve_weight_vector(result.weights, metagraph)
    if not uids:
        log.error("no resolvable uids; setting no weights for round %d", round_id)
        return result.leader

    ok, message = submit_weights(
        subtensor, wallet, config.netuid, uids, values, version_key=__spec_version__
    )
    log.info("set_weights over %d uids: %s", len(uids), message)
    if not ok and message == "rate limited":
        # Not an error to retry against: the limit clears with time, and the
        # next round will carry the same information.
        log.info("weight rate limit in effect; next round will resubmit")
    return result.leader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Signet validator")
    add_arguments(parser)
    parser.add_argument("--once", action="store_true", help="run one round and exit")
    args = parser.parse_args(argv)

    config = build_config(args)
    setup_logging(config.log_level)
    log.info("signet validator, spec version %d, netuid %d", __spec_version__, config.netuid)

    try:
        executor = SandboxExecutor()
    except SandboxUnavailable as exc:
        log.error("cannot run submissions: %s", exc)
        return 1

    try:
        corpus = Corpus.load(config.corpus_index, config.corpus_history,
                             bootstrap_history=config.bootstrap_history)
    except (OSError, KeyError, ValueError, CorpusError) as exc:
        log.error("cannot load held-out corpus: %s", exc)
        return 1

    subtensor = connect(config.network)
    wallet = load_wallet(config.wallet_name, config.wallet_hotkey)
    leader: str | None = None

    while True:
        started = time.monotonic()
        round_id = -1
        try:
            round_id = current_block(subtensor) // (C.ROUND_SECONDS // 12)
            leader = run_once(config, subtensor, wallet, corpus, executor, round_id, leader)
        except ChainUnavailable as exc:
            # This side's failure: abstain from the round rather than score a
            # partial field or number the round from a guess.
            log.error("abstaining from round %d: %s", round_id, exc)
            record_abstention(config.records_dir, round_id, "chain", str(exc))
        except InfrastructureError as exc:
            log.error("abstaining from round %d: %s", round_id, exc)
            record_abstention(config.records_dir, round_id, "store", str(exc))
        except CorpusError as exc:
            # Abstain rather than score a round the corpus cannot support
            # honestly. A draw that violates cooldown or source diversity would
            # silently break the grounding measurement.
            log.error("abstaining from round %d: %s", round_id, exc)
            record_abstention(config.records_dir, round_id, "corpus", str(exc))
        except KeyboardInterrupt:
            log.info("interrupted")
            return 0
        except Exception as exc:
            # The unexpected ones need the record most. Logged and left
            # unpublished, an unforeseen failure is indistinguishable in the
            # public history from the validator having been switched off, and
            # the gap sits exactly where the causes nobody predicted are.
            log.exception("round %d failed", round_id)
            record_abstention(
                config.records_dir, round_id, "host",
                f"unhandled {type(exc).__name__}: {exc}",
            )

        if args.once:
            return 0

        elapsed = time.monotonic() - started
        sleep_for = max(60.0, C.ROUND_SECONDS - elapsed)
        log.info("round complete in %.0fs; next in %.0fs", elapsed, sleep_for)
        time.sleep(sleep_for)


if __name__ == "__main__":
    sys.exit(main())
