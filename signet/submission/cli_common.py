"""Arguments and wallet loading shared by the submission commands."""

from __future__ import annotations

import argparse
import os

from signet.submission.client import DEFAULT_API_URL
from signet.submission.miner_flow import Wallet


def add_wallet_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--wallet.name", dest="wallet_name",
                        default=os.environ.get("SIGNET_WALLET_NAME", "default"))
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey",
                        default=os.environ.get("SIGNET_WALLET_HOTKEY", "default"))
    parser.add_argument("--wallet.path", dest="wallet_path",
                        default=os.environ.get("SIGNET_WALLET_PATH"))


def add_api_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--api-url", default=os.environ.get("SIGNET_API_URL", DEFAULT_API_URL))
    parser.add_argument("--api-hotkey", default=os.environ.get("SIGNET_API_HOTKEY"),
                        help="refuse to talk to an API that does not report this hotkey")


def load_wallet(args: argparse.Namespace) -> Wallet:
    from signet.common import chain

    wallet = chain.load_wallet(args.wallet_name, args.wallet_hotkey, args.wallet_path)
    return Wallet(
        hotkey=wallet.hotkey.ss58_address,
        coldkey=wallet.coldkeypub.ss58_address,
        signer=wallet,
        chain_wallet=wallet,
        unlock_coldkey=wallet.unlock_coldkey,
    )


def connect(network: str):
    from signet.common import chain

    return chain.connect(network)
