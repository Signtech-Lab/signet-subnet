#!/usr/bin/env python3
"""Show your submission for a round, with its receipt verified.

    signet miner status --wallet.name my --wallet.hotkey miner [--round 12]

Without --round, shows the current round's. The receipt is signed by the API's
hotkey; this checks the signature, so a printed "signature valid" is something
you can show anyone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.submission import miner_flow as F  # noqa: E402
from signet.submission.cli_common import (  # noqa: E402
    add_api_arguments,
    add_wallet_arguments,
    load_wallet,
)
from signet.submission.client import ApiClient, ApiError  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--round", type=int, dest="round_id")
    add_wallet_arguments(parser)
    add_api_arguments(parser)
    args = parser.parse_args()

    wallet = load_wallet(args)
    with ApiClient(args.api_url, signer=wallet.signer, api_hotkey=args.api_hotkey) as api:
        try:
            round_id = args.round_id or int(api.round_current()["round_id"])
            view = api.my_submission(round_id)
        except ApiError as exc:
            if exc.code == "no_submission":
                print(f"no submission from {wallet.hotkey} in round {args.round_id or 'current'}")
                return 1
            raise SystemExit(f"the API refused: {exc}") from None
        print("\n".join(F.describe(view, api.api_hotkey)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
