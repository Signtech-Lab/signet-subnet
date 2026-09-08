"""The miner neuron.

A Signet miner does no work at scoring time. It trains a model, publishes one
repository holding the weights and the loader class that opens them, writes a
manifest describing it, and commits one digest on-chain. Then it stops. There is no server to keep up, no latency to
optimise, and no uptime component in the score.

So this is not a long-running loop by default. It builds a submission, checks it
against the rules a validator will apply, commits it, and exits. The
``--watch`` mode exists only to re-commit if a commitment fails to land, not to
serve anything.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from signet import __spec_version__
from signet.common.chain import connect, fetch_metagraph, load_wallet, write_commitment
from signet.common.config import add_arguments, build_config
from signet.common.hashing import manifest_digest
from signet.common.logging import setup_logging
from signet.miner.submit import build_commitment, verify_local_manifest

log = logging.getLogger("signet.miner")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Signet miner — commit a submission")
    add_arguments(parser)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="path to the manifest JSON to commit")
    parser.add_argument("--manifest-uri", required=True,
                        help="immutable location the manifest is published at, e.g. "
                             "https://models.signtech.ai/<repo>/<revision>/manifest.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate and print the payload without committing")
    parser.add_argument("--watch", action="store_true",
                        help="re-check the commitment landed, and re-commit if not")
    args = parser.parse_args(argv)

    config = build_config(args)
    setup_logging(config.log_level)

    manifest, problems = verify_local_manifest(args.manifest)
    if manifest is None:
        for problem in problems:
            log.error("%s", problem)
        return 1
    if problems:
        # These are exactly the checks the validator will run. Committing anyway
        # spends a round to learn something knowable now.
        for problem in problems:
            log.error("would be rejected — %s", problem)
        return 1

    commitment = build_commitment(manifest, args.manifest_uri)
    payload = commitment.encode()

    log.info("manifest digest : %s", manifest_digest(manifest))
    log.info("declared params : %s", f"{manifest.declaration.total_parameters:,}")
    log.info("model           : %s @ %s", manifest.model.repo, manifest.model.revision[:12])
    log.info("entry / runtime : %s in %s", manifest.model.entry, manifest.model.runtime)
    log.info("payload         : %s (%d bytes)", payload, len(payload.encode()))

    if args.dry_run:
        print(json.dumps({"payload": payload, "digest": commitment.digest}, indent=2))
        return 0

    subtensor = connect(config.network)
    wallet = load_wallet(config.wallet_name, config.wallet_hotkey)

    ok, message = write_commitment(subtensor, wallet, config.netuid, commitment)
    if not ok:
        log.error("commit failed: %s", message)
        return 1
    log.info("committed for spec version %d: %s", __spec_version__, message)

    if not args.watch:
        return 0

    hotkey = wallet.hotkey.ss58_address
    while True:
        time.sleep(300)
        metagraph = fetch_metagraph(subtensor, config.netuid)
        landed = next(
            (r for r in metagraph.submissions
             if r.hotkey == hotkey and r.commitment.digest == commitment.digest),
            None,
        )
        if landed is not None:
            log.info("commitment confirmed on chain at block %d", landed.block)
            return 0
        log.warning("commitment not visible; re-committing")
        write_commitment(subtensor, wallet, config.netuid, commitment)


if __name__ == "__main__":
    sys.exit(main())
