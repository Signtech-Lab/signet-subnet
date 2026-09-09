"""The grant service: read requests from chain, seal credentials into the store.

It runs where the project's R2 management token lives, and nowhere else. It
listens on no port. A miner never talks to it; both sides talk to the chain and
to a bucket that is already public.

    for each hotkey with a grant request on chain:
        if the hotkey is not registered on the subnet:      skip
        if a live grant for that request already exists:    skip
        mint a credential scoped to <hotkey>/ and expiring
        seal it to the key the request committed
        publish the ciphertext at grants/<hotkey>.bin

Three things are deliberate.

**Scoped to the hotkey's own prefix.** The credential can write
``<hotkey>/`` and nothing else, so a miner cannot overwrite another
submission even by accident. The manifest's per-file SHA-256 already catches
substitution after commitment; this stops it happening at all.

**Expiring.** A grant is minutes to hours, not forever. A leaked one stops
mattering on its own, which a hand-issued key never does.

**Idempotent.** Re-running it does not re-mint. A miner that commits the same
request twice gets the same grant, and one that commits a *new* public key gets
a new grant, which is how a miner rotates after a leak: commit a fresh key.

The two external systems are interfaces rather than imports: the chain and
Cloudflare are the parts that cannot be exercised in a test, so they are the
parts that are substitutable.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from signet.grants.protocol import Grant, GrantError, GrantRequest, seal_grant

log = logging.getLogger(__name__)

#: How long a minted credential lives. Long enough to upload a multi-gigabyte
#: model on a slow link, short enough that a leak has an end date.
DEFAULT_TTL = timedelta(hours=6)

#: Where a sealed grant is published, relative to the store root.
MAILBOX_PREFIX = "grants/"


class ChainReader(Protocol):
    """The chain, as this service needs it."""

    def commitments(self) -> dict[str, str]:
        """Hotkey -> raw commitment payload, for every hotkey on the subnet."""

    def is_registered(self, hotkey: str) -> bool:
        """Whether the hotkey currently holds a slot."""


class CredentialMinter(Protocol):
    """Whatever issues a prefix-scoped, expiring credential for the store."""

    def mint(self, prefix: str, ttl: timedelta) -> tuple[str, str, str]:
        """Return ``(access_key_id, secret_access_key, session_token)``."""


class Mailbox(Protocol):
    """The public location sealed grants are published to."""

    def put(self, key: str, payload: bytes) -> None: ...

    def get(self, key: str) -> bytes | None: ...


@dataclass(frozen=True)
class GrantService:
    chain: ChainReader
    minter: CredentialMinter
    mailbox: Mailbox
    bucket: str
    endpoint: str
    ttl: timedelta = DEFAULT_TTL

    def mailbox_key(self, hotkey: str) -> str:
        return f"{MAILBOX_PREFIX}{hotkey}.bin"

    def prefix_for(self, hotkey: str) -> str:
        """The only prefix a grant may write. One hotkey, one place."""
        return f"{hotkey}/"

    def run_once(self, now: datetime | None = None) -> dict[str, str]:
        """One pass. Returns hotkey -> what was done, for the operator's log."""
        now = now or datetime.now(UTC)
        outcome: dict[str, str] = {}

        for hotkey, payload in sorted(self.chain.commitments().items()):
            try:
                request = GrantRequest.decode(payload)
            except GrantError:
                continue  # a manifest, or another subnet's commitment

            if not self.chain.is_registered(hotkey):
                # A deregistered hotkey keeps its commitment until it is
                # overwritten. Minting for it would hand write access to a
                # prefix nobody is accountable for.
                outcome[hotkey] = "skipped: not registered"
                continue

            if self._live_grant_matches(hotkey, request, now):
                outcome[hotkey] = "unchanged"
                continue

            try:
                grant = self._mint(hotkey, now)
            except Exception as exc:  # one miner's failure is not the round's
                log.exception("minting for %s failed", hotkey)
                outcome[hotkey] = f"failed: {type(exc).__name__}: {exc}"
                continue

            self.mailbox.put(self.mailbox_key(hotkey), seal_grant(grant, request.public_key))
            # Written after the grant, never before: a marker without its
            # ciphertext would make the next pass skip a miner that has nothing
            # to collect. In the other order a crash costs one redundant mint.
            self.mailbox.put(
                self.mailbox_key(hotkey) + ".meta",
                f"{request.public_key.hex()}|{grant.expires_at}".encode(),
            )
            outcome[hotkey] = "granted"

        return outcome

    def _mint(self, hotkey: str, now: datetime) -> Grant:
        prefix = self.prefix_for(hotkey)
        access_key_id, secret, token = self.minter.mint(prefix, self.ttl)
        return Grant(
            hotkey=hotkey,
            bucket=self.bucket,
            prefix=prefix,
            endpoint=self.endpoint,
            access_key_id=access_key_id,
            secret_access_key=secret,
            session_token=token,
            expires_at=(now + self.ttl).isoformat(),
        )

    def _live_grant_matches(
        self, hotkey: str, request: GrantRequest, now: datetime
    ) -> bool:
        """Is there already a grant for this request that has not expired?

        The mailbox holds ciphertext this service cannot read: it sealed the
        grant to the miner's key, not its own, which is the point. So freshness
        is judged from a marker written beside it rather than by decrypting.
        """
        marker = self.mailbox.get(self.mailbox_key(hotkey) + ".meta")
        if marker is None:
            return False
        try:
            requested, expires = marker.decode("utf-8").split("|", 1)
            return (
                requested == request.public_key.hex()
                and datetime.fromisoformat(expires) > now + timedelta(minutes=5)
            )
        except (UnicodeDecodeError, ValueError):
            return False
