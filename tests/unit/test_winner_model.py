"""`signet miner winner`: a round winner's file, checked against its published hash."""

from __future__ import annotations

import hashlib

import httpx
import pytest

from signet.submission import protocol as P
from signet.submission.client import ApiClient, ApiError
from signet.submission.winner_model import WinnerModelError, fetch_winner, newest_winning_round

BLOB = b"weights" * 1000
SHA = hashlib.sha256(BLOB).hexdigest()
LINK = "https://store.example/frozen/000005/5Winner/model.safetensors?sig=x"


def record(round_id=5, **changes):
    found = {"round_id": round_id, "hotkey": "5Winner", "uid": 19,
             "architecture": "signet-shubert-byt5-v1", "size_bytes": len(BLOB),
             "weights_sha256": SHA, "url": LINK, "expires_in": 3600}
    found.update(changes)
    return found


def client(answers: dict[str, httpx.Response], seen: list | None = None) -> ApiClient:
    def handler(request):
        if seen is not None:
            seen.append(request.url.path)
        return answers.get(request.url.path, httpx.Response(404, json={"detail": "not found"}))

    return ApiClient("https://api.example", transport=httpx.MockTransport(handler))


def downloader(body: bytes = BLOB, calls: list | None = None):
    def download(url, dest, *, max_bytes):
        if calls is not None:
            calls.append((url, max_bytes))
        dest.write_bytes(body)
        return len(body)

    return download


def test_paths():
    assert P.path_winner_model(5) == "/api/rounds/5/winner-model"
    assert P.PATH_RESULTS_ROUNDS == "/api/rounds"


def test_downloads_and_verifies(tmp_path):
    calls = []
    api = client({"/api/rounds/5/winner-model": httpx.Response(200, json=record())})
    found, path, downloaded = fetch_winner(api, 5, tmp_path / "w.safetensors",
                                           download=downloader(calls=calls))
    assert downloaded and path.read_bytes() == BLOB and found["uid"] == 19
    assert calls == [(LINK, len(BLOB))]


def test_newest_round_with_a_winner(tmp_path):
    rounds = {"current_round": {"round_id": 8}, "rounds": [
        {"round_id": 7, "winner": None}, {"round_id": 6, "winner": "5Winner"},
        {"round_id": 5, "winner": "5Other"}]}
    seen = []
    api = client({"/api/rounds": httpx.Response(200, json=rounds),
                  "/api/rounds/6/winner-model": httpx.Response(200, json=record(6))}, seen)
    assert newest_winning_round(api) == 6
    _, path, _ = fetch_winner(api, None, tmp_path, download=downloader())
    assert path == tmp_path / "winner-round-000006.safetensors"
    assert "/api/rounds/6/winner-model" in seen


def test_no_winner_yet():
    api = client({"/api/rounds": httpx.Response(200, json={"rounds": [{"round_id": 1, "winner": None}]})})
    with pytest.raises(WinnerModelError, match="no round has a published winner"):
        fetch_winner(api)


def test_a_round_without_a_winner_is_the_apis_404(tmp_path):
    api = client({})
    with pytest.raises(ApiError) as raised:
        fetch_winner(api, 4, tmp_path / "w.safetensors", download=downloader())
    assert raised.value.status == 404


def test_a_file_that_does_not_match_is_deleted(tmp_path):
    out = tmp_path / "w.safetensors"
    api = client({"/api/rounds/5/winner-model": httpx.Response(200, json=record())})
    with pytest.raises(WinnerModelError, match="sha256"):
        fetch_winner(api, 5, out, download=downloader(b"x" * len(BLOB)))
    assert not out.exists()
    with pytest.raises(WinnerModelError, match="bytes"):
        fetch_winner(api, 5, out, download=downloader(BLOB[:-1]))
    assert not out.exists()


def test_a_matching_file_is_kept(tmp_path):
    out = tmp_path / "w.safetensors"
    out.write_bytes(BLOB)
    calls = []
    api = client({"/api/rounds/5/winner-model": httpx.Response(200, json=record())})
    _, path, downloaded = fetch_winner(api, 5, out, download=downloader(calls=calls))
    assert (path, downloaded, calls) == (out, False, [])


@pytest.mark.parametrize("changes", [
    {"weights_sha256": "AB" * 32}, {"weights_sha256": None}, {"size_bytes": 0},
    {"size_bytes": "10"}, {"url": ""}, {"round_id": 4},
])
def test_a_bad_record_is_refused(tmp_path, changes):
    api = client({"/api/rounds/5/winner-model": httpx.Response(200, json=record(**changes))})
    with pytest.raises(WinnerModelError):
        fetch_winner(api, 5, tmp_path / "w.safetensors", download=downloader())
