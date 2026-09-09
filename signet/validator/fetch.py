"""Artifact retrieval and verification.

Every declared file is read from the subnet's submission store and its SHA-256
recomputed against the manifest. Weights and the loader code sit under the same
key prefix and are hashed the same way, so neither can change without the
manifest's digest exposing it: which is why the store needs no trust: it
supplies availability, and the chain supplies integrity.

Everything is content-addressed on disk. Two submissions declaring the same
revision share one cached copy, which matters: a round scores up to 64
submissions and a naive fetcher would download the same popular base model
dozens of times.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from signet.common.hashing import verify_files
from signet.common.http import USER_AGENT
from signet.common.schemas import GateVerdict, Manifest
from signet.scoring import gates

log = logging.getLogger(__name__)

#: Sent on every read. The store is fronted by a proxy that rejects default
#: library agents, and being rejected is not the submission's fault. Defined
#: once in signet.common.http, because the same omission broke the grant fetch.
_USER_AGENT = USER_AGENT


@dataclass
class FetchError(Exception):
    """Retrieval failed for a reason attributable to the submission."""

    code: str
    detail: str


class ArtifactFetcher:
    """Fetches and verifies submission weights into a content-addressed cache."""

    #: Per-file read timeout. Operational, not consensus.
    timeout_seconds: int = 300

    #: One lock per cache entry, shared by every fetcher in the process.
    #:
    #: A round scores submissions concurrently, and the cache is keyed by the
    #: model rather than by the miner, so two hotkeys submitting the same model
    #: resolve to the same directory. That is not an edge case: it is the
    #: duplicate submission the R15 rule exists for, so it is expected traffic.
    #: Without this the two downloads interleave into the same files, the hash
    #: check then fails, and *both* miners are rejected for a race inside the
    #: validator. Downloading twice would only waste bandwidth; corrupting the
    #: file costs somebody a round.
    _entry_locks: dict[Path, threading.Lock] = {}
    _registry_lock = threading.Lock()

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def _lock_for(cls, target: Path) -> threading.Lock:
        with cls._registry_lock:
            return cls._entry_locks.setdefault(target, threading.Lock())

    def _cache_path(self, manifest: Manifest) -> Path:
        # Keyed by provider, repo, revision *and the declared file set*. The
        # first three identify immutable content, but the whole directory is
        # mounted at /model and every model file under it is counted against
        # the cap: so two submissions on the same revision declaring different
        # files must not share one directory, or the second is charged for the
        # first's weights.
        safe_repo = manifest.model.repo.replace("/", "__")
        files_key = hashlib.sha256(
            json.dumps(dict(manifest.model.files_sha256), sort_keys=True).encode()
        ).hexdigest()[:16]
        return (self.cache_dir / manifest.model.provider / safe_repo
                / manifest.model.revision / files_key)

    def fetch(self, manifest: Manifest) -> tuple[Path, list[GateVerdict]]:
        """Retrieve weights and verify them. Returns (weights_dir, verdicts)."""
        verdicts: list[GateVerdict] = []
        target = self._cache_path(manifest)

        try:
            # Held across the completeness check as well as the download: two
            # threads that both saw an incomplete cache would otherwise both
            # download into it. The second caller finds the entry complete and
            # falls straight through to hashing.
            with self._lock_for(target):
                if not self._is_complete(target, manifest):
                    self._download(manifest, target)
            verdicts.append(gates.gate_weights_reachable(True))
        except FetchError as exc:
            verdicts.append(gates.gate_weights_reachable(False, exc.detail))
            return target, verdicts
        except Exception as exc:
            # A full disk, a DNS outage or a rate limit is this validator's
            # problem. Published as R02 it would read as "the miner's revision
            # is unreachable" and cost them the round, so it is raised for the
            # round to abstain on instead.
            raise RuntimeError(
                f"fetching {manifest.model.repo}@{manifest.model.revision[:12]} failed: "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        ok, problems = verify_files(manifest.model.files_sha256, target)
        verdicts.append(gates.gate_weight_hashes(ok, problems))
        return target, verdicts

    def _is_complete(self, target: Path, manifest: Manifest) -> bool:
        """Whether the cache already holds every declared file.

        Presence only: hashes are checked afterwards regardless, so a truncated
        or tampered cache entry is caught by the same gate that catches a
        tampered download rather than by a separate code path.
        """
        return target.is_dir() and all(
            (target / name).is_file() for name in manifest.model.files_sha256
        )

    def _download(self, manifest: Manifest, target: Path) -> None:
        """Fetch every declared file into ``target``.

        Plain HTTPS from the subnet's public read base: no credentials, no SDK,
        nothing a validator has to be granted. Integrity does not depend on the
        store: every file is hashed against the manifest immediately after, and
        the manifest's digest is on chain.
        """
        import urllib.error
        import urllib.request

        target.mkdir(parents=True, exist_ok=True)
        base = manifest.model.base_url
        for name in sorted(manifest.model.files_sha256):
            url = f"{base}/{name}"
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            # A real User-Agent, because the store sits behind a proxy that
            # refuses the default one: and a refusal there would otherwise
            # read as the miner having published nothing.
            request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            try:
                with (
                    urllib.request.urlopen(request, timeout=self.timeout_seconds) as response,
                    open(destination, "wb") as fh,
                ):
                    shutil.copyfileobj(response, fh)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    # The object is not there: the submission declared a file it
                    # never published, which is its own failure.
                    raise FetchError(
                        "R02", f"{name!r} is not published at {url}"
                    ) from exc
                # Anything else (a proxy refusing us, the store erroring) is
                # about this validator's access, not the submission's contents.
                raise RuntimeError(
                    f"cannot read {url}: HTTP {exc.code}"
                ) from exc
            except urllib.error.URLError as exc:
                # The store or this validator's network: not the miner.
                raise RuntimeError(f"cannot reach {url}: {exc.reason}") from exc

