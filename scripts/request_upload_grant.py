#!/usr/bin/env python3
"""Ask for upload access, by writing one line on chain.

    python scripts/request_upload_grant.py --wallet.name my --wallet.hotkey miner

Generates an X25519 keypair, keeps the secret in `~/.signet/grant-key.json`
(mode 0600) and commits the public half. The grant service reads it, seals a
prefix-scoped credential to that key, and publishes the ciphertext where anyone
can fetch it and only you can open it.

Two things worth knowing:

* **This overwrites your manifest commitment**, because a hotkey has one
  commitment slot. Run this before uploading and commit the manifest afterwards,
  which is the order `neurons/miner.py --dry-run` then upload then commit
  already follows.
* **Rotating is committing a new key.** If the secret leaks, run this again: the
  service mints a fresh grant for the new key, and the old ciphertext becomes
  undecryptable by anyone including you.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.common.chain import connect, load_wallet, write_raw_commitment  # noqa: E402
from signet.grants.protocol import GrantRequest, new_keypair  # noqa: E402

DEFAULT_KEY_PATH = Path.home() / ".signet" / "grant-key.json"


def save_key(path: Path, private) -> None:
    """Write the secret readable only by its owner, and never anywhere else."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "signet-grant-key/1",
        "private_key_pem": private.export_key(format="PEM"),
    }
    # Created 0600 rather than written and chmod'd: between the two there is a
    # window where the secret is on disk and world-readable.
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wallet.name", dest="wallet_name", required=True)
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", required=True)
    parser.add_argument("--netuid", type=int, required=True)
    parser.add_argument("--network", default="finney")
    parser.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    parser.add_argument("--print-only", action="store_true",
                        help="write the key and print the payload, commit nothing")
    args = parser.parse_args()

    public, private = new_keypair()
    save_key(args.key_path, private)
    payload = GrantRequest(public_key=public).encode()
    print(f"key written to {args.key_path} (mode 0600)")
    print(f"commitment payload ({len(payload.encode())} bytes): {payload}")

    if args.print_only:
        return 0

    # Through signet.common.chain, the same call the manifest commitment uses:
    # one slot per hotkey, one implementation of the write.
    wallet = load_wallet(args.wallet_name, args.wallet_hotkey)
    subtensor = connect(args.network)
    ok, message = write_raw_commitment(subtensor, wallet, args.netuid, payload)
    if not ok:
        print(f"commitment failed: {message}", file=sys.stderr)
        return 1
    print(f"committed for {wallet.hotkey.ss58_address} on netuid {args.netuid}")
    print("collect the grant with: python scripts/fetch_upload_grant.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
