#!/usr/bin/env python3
"""Download a round's winning weights file and verify its hash.

    signet miner winner [--round 12] [--out ./winner.safetensors]

Without --round, the newest round with a published winner. The file is checked
against the size and SHA-256 the API publishes for it; a file that does not
match is deleted. It can be passed to `signet miner train --init`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.common.http import FetchError  # noqa: E402
from signet.submission.cli_common import add_api_arguments  # noqa: E402
from signet.submission.client import ApiClient, ApiError  # noqa: E402
from signet.submission.winner_model import WinnerModelError, fetch_winner  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--round", type=int, dest="round_id")
    parser.add_argument("--out", type=Path, default=None,
                        help="file or directory to write to "
                             "(default ./winner-round-<round>.safetensors)")
    add_api_arguments(parser)
    args = parser.parse_args()

    with ApiClient(args.api_url, api_hotkey=args.api_hotkey) as api:
        try:
            record, path, downloaded = fetch_winner(api, args.round_id, args.out)
        except ApiError as exc:
            raise SystemExit(f"the API refused: {exc}") from None
        except (WinnerModelError, FetchError) as exc:
            raise SystemExit(str(exc)) from None
    print(f"round {record['round_id']} winner: UID {record.get('uid')}, {record.get('hotkey')}, "
          f"{record.get('architecture')}")
    print(f"{'downloaded' if downloaded else 'already present'}: {path} "
          f"({record['size_bytes']:,} bytes)")
    print(f"sha256 {record['weights_sha256']} verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
