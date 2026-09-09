"""Minting a prefix-scoped, expiring R2 credential.

Cloudflare's R2 temporary credentials API takes a parent token and returns a
short-lived key restricted to a bucket and, optionally, to object paths under a
prefix. That prefix restriction is the whole mechanism: without it a grant would
be write access to the entire store and this package would only be moving the
same problem behind an automated door.

The management token stays on the machine running the service and appears in no
grant, no log line and no bucket. It is the one long-lived secret in the design,
and it belongs to the project rather than to any miner.

Kept behind ``CredentialMinter`` so a test can exercise the service without a
Cloudflare account and without the temptation to point it at the real one.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import timedelta

API = "https://api.cloudflare.com/client/v4"


class MintError(RuntimeError):
    """Cloudflare refused to issue a credential."""


@dataclass(frozen=True)
class CloudflareMinter:
    """Issues temporary R2 credentials scoped to one bucket and one prefix."""

    account_id: str
    parent_access_key_id: str
    api_token: str
    bucket: str

    def mint(self, prefix: str, ttl: timedelta) -> tuple[str, str, str]:
        body = {
            "bucket": self.bucket,
            "parentAccessKeyId": self.parent_access_key_id,
            "permission": "object-read-write",
            "ttlSeconds": int(ttl.total_seconds()),
            # The restriction that makes a grant safe to hand out. Cloudflare
            # scopes the credential to these paths; a request outside them is
            # refused by R2 rather than by anything on our side.
            "prefixes": [prefix],
        }
        request = urllib.request.Request(
            f"{API}/accounts/{self.account_id}/r2/temp-access-credentials",
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            # Deliberately does not echo the response body: it is an auth error
            # from a call carrying the management token, and this string ends up
            # in an operator's log.
            raise MintError(
                f"Cloudflare refused to mint for {prefix!r}: HTTP {exc.code}"
            ) from None
        except urllib.error.URLError as exc:
            raise MintError(f"could not reach Cloudflare: {exc.reason}") from None

        if not payload.get("success"):
            errors = "; ".join(
                str(item.get("message", item)) for item in payload.get("errors", [])
            )
            raise MintError(f"Cloudflare refused to mint for {prefix!r}: {errors}")

        result = payload.get("result") or {}
        try:
            return (
                result["accessKeyId"],
                result["secretAccessKey"],
                result["sessionToken"],
            )
        except KeyError as exc:
            raise MintError(
                f"Cloudflare's response omitted {exc.args[0]}"
            ) from None
