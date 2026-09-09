#!/usr/bin/env python3
"""Run the upload-grant service. The project runs this; nobody else does.

    export SIGNET_CF_ACCOUNT_ID=...        # the R2 account
    export SIGNET_CF_API_TOKEN=...         # management token, stays on this host
    export SIGNET_CF_PARENT_KEY_ID=...     # the R2 token's access key id
    export SIGNET_R2_BUCKET=signet-submissions
    export SIGNET_R2_ENDPOINT=https://<account>.r2.cloudflarestorage.com

`SIGNET_CF_PARENT_SECRET` is optional: Cloudflare derives an R2 token's S3
secret as the SHA-256 of the token value, so it is computed from the API token
unless you set it. Set it only if your key pair was made some other way.

    python scripts/grant_service.py --netuid <n> --once

It listens on nothing. Requests arrive as on-chain commitments and grants leave
through the same public bucket everything else is read from, so this can run
behind a firewall with no inbound rule at all.

`--once` does a single pass, which is what a systemd timer or a cron entry
wants. Without it the service loops on `--interval`.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.common.chain import ChainUnavailable, connect, fetch_commitments  # noqa: E402
from signet.common.logging import setup_logging  # noqa: E402
from signet.grants.cloudflare import CloudflareMinter  # noqa: E402
from signet.grants.service import GrantService  # noqa: E402

log = logging.getLogger("signet.grants")


class SubtensorChain:
    """The chain, read through the same layer the validator and miner use.

    ``signet.common.chain`` is the only place that knows the SDK's shape, so this
    service cannot drift onto a different API from the neurons that must agree
    with it.
    """

    def __init__(self, netuid: int, network: str):
        self.netuid = netuid
        self.subtensor = connect(network)
        self._registered: set[str] = set()

    def commitments(self) -> dict[str, str]:
        """Raw payloads for every hotkey. A read failure is raised, not skipped.

        Returning an empty mapping when the chain is unreachable would read to
        the caller as "nobody asked for a grant", and every waiting miner would
        be told nothing was pending while the service logged a clean pass.
        """
        try:
            payloads, registered = fetch_commitments(self.subtensor, self.netuid)
        except Exception as exc:
            raise ChainUnavailable(
                f"could not read netuid {self.netuid}: {type(exc).__name__}: {exc}"
            ) from exc
        self._registered = registered
        return payloads

    def is_registered(self, hotkey: str) -> bool:
        return hotkey in self._registered


class R2Mailbox:
    """The public bucket the sealed grants are published to."""

    def __init__(self, bucket: str, endpoint: str, minter: CloudflareMinter):
        import boto3

        self.bucket = bucket
        self.client = boto3.client(
            "s3", endpoint_url=endpoint,
            aws_access_key_id=minter.parent_access_key_id,
            aws_secret_access_key=os.environ["SIGNET_CF_PARENT_SECRET"],
            region_name="auto",
        )

    def put(self, key: str, payload: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=payload)

    def get(self, key: str) -> bytes | None:
        """The stored bytes, or None only when there is genuinely nothing there.

        The service reads this to decide whether a live grant already covers a
        request. Answering None to a credential or connectivity error would make
        every pass mint again, publishing a fresh credential per pass and
        invalidating the one the miner is uploading with.
        """
        from botocore.exceptions import ClientError

        try:
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--netuid", type=int, required=True)
    parser.add_argument("--network", default="finney")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--interval", type=int, default=300)
    args = parser.parse_args()
    setup_logging()

    required = ("SIGNET_CF_ACCOUNT_ID", "SIGNET_CF_API_TOKEN", "SIGNET_CF_PARENT_KEY_ID",
                "SIGNET_R2_BUCKET", "SIGNET_R2_ENDPOINT")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"set {', '.join(missing)} first; see this file's docstring")

    # Cloudflare derives the S3 secret for an R2 API token as the SHA-256 of the
    # token value, and shows the pair once at creation. Operators reliably end up
    # with a key id and a secret that do not go together, which surfaces only as
    # SignatureDoesNotMatch on the first write. Deriving it here removes the
    # chance to mismatch them; an explicitly set secret still wins, because a
    # token created some other way may not follow the derivation.
    if not os.environ.get("SIGNET_CF_PARENT_SECRET"):
        os.environ["SIGNET_CF_PARENT_SECRET"] = hashlib.sha256(
            os.environ["SIGNET_CF_API_TOKEN"].encode()
        ).hexdigest()
        log.info("derived the parent S3 secret from the API token")

    minter = CloudflareMinter(
        account_id=os.environ["SIGNET_CF_ACCOUNT_ID"],
        parent_access_key_id=os.environ["SIGNET_CF_PARENT_KEY_ID"],
        api_token=os.environ["SIGNET_CF_API_TOKEN"],
        bucket=os.environ["SIGNET_R2_BUCKET"],
    )
    service = GrantService(
        chain=SubtensorChain(args.netuid, args.network),
        minter=minter,
        mailbox=R2Mailbox(os.environ["SIGNET_R2_BUCKET"], os.environ["SIGNET_R2_ENDPOINT"], minter),
        bucket=os.environ["SIGNET_R2_BUCKET"],
        endpoint=os.environ["SIGNET_R2_ENDPOINT"],
    )

    while True:
        for hotkey, outcome in service.run_once().items():
            # "unchanged" is the steady state and would drown the log.
            if outcome != "unchanged":
                log.info("%s: %s", hotkey, outcome)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
