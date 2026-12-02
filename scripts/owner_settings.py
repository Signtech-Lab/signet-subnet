#!/usr/bin/env python3
"""Show or change the submission settings the API is running with.

    signet owner settings                         # what is in force, and what is scheduled
    signet owner settings --post settings.json \\
        --wallet.name owner --wallet.hotkey admin [--effective-from 2027-01-05T00:00:00Z]

A posted document replaces the whole settings set; take the current one from the
first command as a starting point. It takes effect one hour after posting at the
earliest (or at --effective-from, if later), except a change to
submissions_open alone, which applies at once. The API keeps every version.

The request is signed by the hotkey you pass, which must be on the API's admin
list. The API also checks on chain that the fee hotkey belongs to the fee
coldkey before it stores the document.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.submission.cli_common import (  # noqa: E402
    add_api_arguments,
    add_wallet_arguments,
    load_wallet,
)
from signet.submission.client import ApiClient, ApiError  # noqa: E402
from signet.submission.settings import SettingsError, SubmissionSettings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--post", type=Path, metavar="FILE",
                        help="post this settings document as a new version")
    parser.add_argument("--effective-from", dest="effective_from",
                        help="ISO-8601 UTC time; default is the earliest allowed")
    parser.add_argument("--note", default="", help="why, recorded with the version")
    add_wallet_arguments(parser)
    add_api_arguments(parser)
    args = parser.parse_args()

    if args.post is None:
        with ApiClient(args.api_url, api_hotkey=args.api_hotkey) as api:
            print(json.dumps(api.settings(), indent=1, sort_keys=True))
        return 0

    try:
        document = json.loads(args.post.read_text(encoding="utf-8"))
        settings = SubmissionSettings.from_dict(document)
    except (OSError, json.JSONDecodeError, SettingsError) as exc:
        raise SystemExit(f"{args.post}: {exc}") from None

    wallet = load_wallet(args)
    body = {"settings": settings.to_dict(), "effective_from": args.effective_from,
            "note": args.note}
    with ApiClient(args.api_url, signer=wallet.signer, api_hotkey=args.api_hotkey) as api:
        try:
            result = api.post_settings(body)
        except ApiError as exc:
            raise SystemExit(f"the API refused: {exc}") from None
    print(f"version {result['version']} takes effect at {result['effective_from']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
