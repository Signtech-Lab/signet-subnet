#!/usr/bin/env python3
"""Fetch each round's models and evaluation data from the owner's API, verified.

    signet validator sync --wallet.name my --wallet.hotkey validator --api-hotkey <SS58>
    signet validator sync ... --round 12        # one round, now, then exit

Left running, it records each round's published commitment while the round is
open, syncs the round's accepted models once they are final, and fetches the
round's clips once the API releases them (a set time after close). Everything lands
under --state-dir/rounds/<round>/. The clips are private: never publish them.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.common import chain  # noqa: E402
from signet.evaldata.bundle import EvalFormatError  # noqa: E402
from signet.evaldata.sync import Sync, ValidatorApi  # noqa: E402
from signet.submission.cli_common import add_api_arguments, add_wallet_arguments  # noqa: E402
from signet.submission.client import ApiError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--state-dir", type=Path, default=Path("./state/eval"),
                        help="where rounds are written (default ./state/eval)")
    parser.add_argument("--round", type=int, dest="round_id",
                        help="fetch this round once and exit")
    parser.add_argument("--poll-seconds", type=int, default=60)
    add_wallet_arguments(parser)
    add_api_arguments(parser)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not args.api_hotkey:
        raise SystemExit("pass --api-hotkey (or SIGNET_API_HOTKEY): every signature is checked "
                         "against it, so it must come from you, not from the API")
    hotkey = chain.load_wallet(args.wallet_name, args.wallet_hotkey, args.wallet_path).hotkey
    with ValidatorApi(args.api_url, signer=hotkey, api_hotkey=args.api_hotkey) as api:
        sync = Sync(api=api, state=args.state_dir)
        if args.round_id is None:
            sync.run(poll_seconds=args.poll_seconds)
            return 0
        try:
            status = sync.fetch_round(args.round_id)
        except (ApiError, EvalFormatError) as exc:
            raise SystemExit(f"round {args.round_id}: {exc}") from None
    print(json.dumps(status, indent=1, sort_keys=True))
    return 0 if status.get("models") and status.get("eval") else 1


if __name__ == "__main__":
    raise SystemExit(main())
