#!/usr/bin/env python3
"""Submit a model for the current round: check, pay, upload, confirm.

    signet miner submit --weights ./model.safetensors \\
        --wallet.name my --wallet.hotkey miner

One hotkey submits once per round, and one coldkey submits through one hotkey
per round. The command:

1. checks the file against the round's architecture and limits (nothing is paid
   for a file the API would refuse);
2. pays the round's fee from your coldkey by burning Signet alpha
   (``burn_alpha``): nobody receives it, and it is not refundable. By default
   the alpha is burned from stake you hold on your mining hotkey; pass
   --stake-from to burn stake you hold on another hotkey;
3. asks the API for upload access, signed by your hotkey;
4. uploads the file and waits for the API's signed receipt.

Interrupted after paying? Run the same command again: the payment is saved under
~/.signet/payments and reused, and a slot already granted for the same file is
resumed rather than paid for twice.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.common.chain import block_hash  # noqa: E402
from signet.submission import miner_flow as F  # noqa: E402
from signet.submission.cli_common import (  # noqa: E402
    add_api_arguments,
    add_wallet_arguments,
    connect,
    load_wallet,
)
from signet.submission.client import ApiClient, ApiError  # noqa: E402
from signet.submission.payment import PaymentRef  # noqa: E402


def resolve_payment(text: str | None, network: str) -> PaymentRef | None:
    """``--payment <block>-<extrinsic>``, with the block hash read from chain."""
    if not text:
        return None
    try:
        number, index = (int(part) for part in text.split("-"))
    except ValueError:
        raise SystemExit("--payment takes <block>-<extrinsic index>, for example 9634350-11") from None
    found = block_hash(connect(network), number)
    if found is None:
        raise SystemExit(f"block {number} not found")
    return PaymentRef(number, found, index)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", type=Path, required=True,
                        help="the model.safetensors to submit")
    parser.add_argument("--architecture",
                        help="architecture id; optional when the round accepts only one")
    parser.add_argument("--stake-from", dest="stake_from",
                        help="hotkey your alpha is staked on (default: the mining hotkey)")
    parser.add_argument("--payment",
                        help="use this earlier payment, as <block>-<extrinsic index>")
    parser.add_argument("--network", default=os.environ.get("SIGNET_NETWORK", "finney"),
                        help="chain to pay the fee on: a network name or a websocket URL you "
                             "trust (default: $SIGNET_NETWORK or finney). Never taken from the API")
    parser.add_argument("--yes", action="store_true", help="pay without asking")
    parser.add_argument("--wait-minutes", type=float, default=30.0,
                        help="how long to wait for the API's decision (default 30)")
    add_wallet_arguments(parser)
    add_api_arguments(parser)
    args = parser.parse_args()

    if not args.weights.is_file():
        raise SystemExit(f"{args.weights} is not a file")
    wallet = load_wallet(args)

    def confirm(question: str) -> bool:
        if args.yes:
            return True
        return input(f"{question} [y/N] ").strip().lower() in {"y", "yes"}

    with ApiClient(args.api_url, signer=wallet.signer, api_hotkey=args.api_hotkey) as api:
        try:
            payment = resolve_payment(args.payment, args.network)
            deps = F.Deps(api=api, connect_chain=connect, upload=_upload, confirm=confirm,
                          network=args.network)
            view = F.submit(
                deps=deps, wallet=wallet, weights=args.weights, architecture=args.architecture,
                source_hotkey=args.stake_from, payment_override=payment,
                wait_seconds=args.wait_minutes * 60,
            )
        except F.Refused as exc:
            raise SystemExit(str(exc)) from None
        except ApiError as exc:
            raise SystemExit(f"the API refused: {exc}") from None
        print("\n".join(F.describe(view, api.api_hotkey)))
    return 0 if view["status"] in ("accepted", "uploaded") else 1


def _upload(path: Path, grant) -> None:
    from signet.submission.upload import upload_weights

    total = path.stat().st_size
    sent = [0, -1]

    def progress(chunk: int) -> None:
        sent[0] += chunk
        percent = int(100 * sent[0] / total) if total else 100
        if percent != sent[1]:
            sent[1] = percent
            print(f"\r  {percent:3d}%  {sent[0]:,} / {total:,} bytes", end="", file=sys.stderr)

    upload_weights(path, grant, progress=progress)
    print(file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
