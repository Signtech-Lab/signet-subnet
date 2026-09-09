#!/usr/bin/env python3
"""Collect the sealed grant and print the environment to upload with.

    eval "$(signet miner fetch --hotkey <ss58> --export)"
    signet miner upload --model-dir ./my-model ...

The mailbox is public: the ciphertext is fetched over plain HTTPS with no
credentials, exactly like a submission. It is sealed to the key you committed,
so nobody else can open it and the bucket needs no access control.

The grant is checked before it is used. A grant for another hotkey's prefix, or
one that has already expired, is refused rather than exported: a credential that
does not do what it says is worth failing on, and the failure here is cheaper
than the failure at upload time.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Crypto.PublicKey import ECC  # noqa: E402

from signet.common import constants as C  # noqa: E402
from signet.common.http import FetchError, fetch_bytes  # noqa: E402
from signet.grants.protocol import GrantError, open_grant  # noqa: E402
from signet.grants.service import MAILBOX_PREFIX  # noqa: E402

DEFAULT_KEY_PATH = Path.home() / ".signet" / "grant-key.json"


def load_key(path: Path) -> ECC.EccKey:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(
            f"no grant key at {path}: run signet miner grant first ({exc})"
        ) from None
    return ECC.import_key(payload["private_key_pem"])


def fetch(url: str) -> bytes:
    """The mailbox is public, so this needs no credential: only the header.

    Without an explicit User-Agent, Cloudflare answers the default
    ``Python-urllib`` one with 403 on an object anyone can read, which is why
    this goes through ``signet.common.http`` rather than calling urlopen.
    """
    try:
        return fetch_bytes(url, timeout=60)
    except FetchError as exc:
        if "HTTP 404" in str(exc):
            raise SystemExit(
                "no grant published for that hotkey yet. The service reads the "
                "chain on a cycle; commit the request, then try again shortly."
            ) from None
        raise SystemExit(f"fetching the grant failed: {exc}") from None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hotkey", required=True, help="your ss58 address")
    parser.add_argument("--key-path", type=Path, default=DEFAULT_KEY_PATH)
    parser.add_argument("--base", default=C.SUBMISSION_BASE_URL,
                        help="where the mailbox is published")
    parser.add_argument("--export", action="store_true",
                        help="print shell exports instead of a summary")
    args = parser.parse_args()

    sealed = fetch(f"{args.base.rstrip('/')}/{MAILBOX_PREFIX}{args.hotkey}.bin")
    try:
        grant = open_grant(sealed, load_key(args.key_path))
    except GrantError as exc:
        raise SystemExit(
            f"could not open the grant: {exc}\n"
            "If you committed a new request key, the old ciphertext will not "
            "open with it; wait for the service to publish the new one."
        ) from None

    if grant.hotkey != args.hotkey:
        raise SystemExit(
            f"this grant is for {grant.hotkey}, not {args.hotkey}; refusing to use it"
        )
    if grant.expired():
        raise SystemExit(
            f"the grant expired at {grant.expires_at}; commit a fresh request key"
        )

    if args.export:
        for name, value in (
            ("SIGNET_R2_ENDPOINT", grant.endpoint),
            ("SIGNET_R2_ACCESS_KEY_ID", grant.access_key_id),
            ("SIGNET_R2_SECRET_ACCESS_KEY", grant.secret_access_key),
            ("SIGNET_R2_SESSION_TOKEN", grant.session_token),
            ("SIGNET_R2_BUCKET", grant.bucket),
            ("SIGNET_R2_PREFIX", grant.prefix),
        ):
            if value:
                print(f"export {name}={shlex.quote(value)}")
        return 0

    print(f"grant for {grant.hotkey}")
    print(f"  bucket   {grant.bucket}")
    print(f"  prefix   {grant.prefix}   (the only place it may write)")
    print(f"  expires  {grant.expires_at}")
    print("\nexport it with: --export, then run signet miner upload")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
