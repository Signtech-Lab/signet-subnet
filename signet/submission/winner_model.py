"""Download a round winner's weights file and check it against the published hash."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from signet.common import http
from signet.common.hashing import sha256_file
from signet.submission.client import ApiClient

_SHA256 = re.compile(r"^[0-9a-f]{64}$")

Download = Callable[..., int]


class WinnerModelError(RuntimeError):
    """No winner to download, or the file does not match its record."""


def newest_winning_round(api: ApiClient) -> int:
    """The newest round with a published winner."""
    for listed in api.rounds().get("rounds") or []:
        if isinstance(listed, dict) and listed.get("winner"):
            return int(listed["round_id"])
    raise WinnerModelError("no round has a published winner yet")


def check_record(record: dict, round_id: int) -> dict:
    """The API's record of the winner's file, checked for the fields a download needs."""
    sha, size, url = record.get("weights_sha256"), record.get("size_bytes"), record.get("url")
    if record.get("round_id") != round_id:
        raise WinnerModelError(f"asked for round {round_id}, got round {record.get('round_id')}")
    if not (isinstance(sha, str) and _SHA256.match(sha)):
        raise WinnerModelError(f"round {round_id}: the record has no valid weights_sha256")
    if not (isinstance(size, int) and size > 0):
        raise WinnerModelError(f"round {round_id}: the record has no valid size_bytes")
    if not (isinstance(url, str) and url):
        raise WinnerModelError(f"round {round_id}: the record has no download link")
    return record


def default_path(round_id: int) -> Path:
    return Path(f"winner-round-{round_id:06d}.safetensors")


def fetch_winner(api: ApiClient, round_id: int | None = None, out: Path | None = None, *,
                 download: Download = http.download) -> tuple[dict, Path, bool]:
    """Download the round's winning file to ``out``. Returns (record, path, downloaded).

    Without ``round_id``, the newest round with a winner. A file already at
    ``out`` with the right hash is kept and nothing is downloaded. A downloaded
    file whose size or hash differs from the record is deleted.
    """
    if round_id is None:
        round_id = newest_winning_round(api)
    record = check_record(api.winner_model(round_id), round_id)
    path = out if out is not None else default_path(round_id)
    if path.is_dir():
        path = path / default_path(round_id).name
    expected = record["weights_sha256"]
    if path.is_file() and path.stat().st_size == record["size_bytes"] \
            and sha256_file(path) == expected:
        return record, path, False
    download(record["url"], path, max_bytes=record["size_bytes"])
    size = path.stat().st_size
    if size != record["size_bytes"]:
        path.unlink(missing_ok=True)
        raise WinnerModelError(f"round {round_id}: downloaded {size} bytes, "
                               f"expected {record['size_bytes']}")
    found = sha256_file(path)
    if found != expected:
        path.unlink(missing_ok=True)
        raise WinnerModelError(f"round {round_id}: the downloaded file's sha256 is {found}, "
                               f"expected {expected}")
    return record, path, True
