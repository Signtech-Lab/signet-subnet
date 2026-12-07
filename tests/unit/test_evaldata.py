"""A validator's checks on a round's evaluation data.

The owner writes bundles with its own code, outside this repository; these
tests build them by hand, so every rule a bundle must pass is pinned here.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from signet.common import chain
from signet.common.hashing import canonical_json
from signet.common.http import FetchError
from signet.evaldata.bundle import (
    RELEASE_FORMAT,
    EvalFormatError,
    Manifest,
    ManifestClip,
    check_release,
    path_validator_bundle,
    unpack,
    verify_bundle,
    verify_release,
)
from signet.evaldata.sync import CommitmentLog, RoundFiles, Sync, ValidatorApi, fetch_models
from signet.evaluation.policy import ScoringPolicy
from signet.submission import protocol as P
from signet.submission.client import ApiError
from signet.submission.settings import DEFAULTS

API = chain.keypair_from_secret("//Signet-Test-API")
OTHER = chain.keypair_from_secret("//Signet-Test-Other")


def clip_bytes(i: int) -> bytes:
    return hashlib.sha256(f"clip {i}".encode()).digest() * (5 + i)


def manifest(round_id: int = 7, n: int = 3, salt: str = "22" * 32) -> Manifest:
    clips = tuple(ManifestClip(i, len(clip_bytes(i)), hashlib.sha256(clip_bytes(i)).hexdigest(),
                               3.5, f"the reference of clip {i}") for i in range(n))
    return Manifest(round_id, salt, clips)


def tar_of(members: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def members_of(m: Manifest) -> list[tuple[str, bytes]]:
    return [("manifest.json", m.canonical())] + [(c.member, clip_bytes(c.index)) for c in m.clips]


def write(tmp_path: Path, blob: bytes, name: str = "bundle.tar") -> Path:
    path = tmp_path / name
    path.write_bytes(blob)
    return path


# ---------------------------------------------------------------------------
# the bundle
# ---------------------------------------------------------------------------


class TestBundle:
    def test_a_correct_bundle_passes_and_unpacks(self, tmp_path):
        m = manifest()
        blob = tar_of(members_of(m))
        path = write(tmp_path, blob)
        got = verify_bundle(path, commitment=m.commitment(), round_id=7, clip_count=3,
                            bundle_sha256=hashlib.sha256(blob).hexdigest())
        assert got == m
        out = unpack(path, got, tmp_path / "eval")
        assert (out / "clips/0002.mp4").read_bytes() == clip_bytes(2)
        assert (out / "manifest.json").read_bytes() == m.canonical()

    @pytest.mark.parametrize("tamper", ["swap", "extra", "drop", "rename", "flip", "traversal"])
    def test_any_change_is_refused(self, tmp_path, tamper):
        m = manifest()
        members = members_of(m)
        if tamper == "swap":
            members[1], members[2] = members[2], members[1]
        elif tamper == "extra":
            members.append(("clips/0003.mp4", b"x"))
        elif tamper == "drop":
            members.pop()
        elif tamper == "rename":
            members[1] = ("clips/0000.MP4", members[1][1])
        elif tamper == "flip":
            data = bytearray(members[2][1])
            data[0] ^= 1
            members[2] = (members[2][0], bytes(data))
        else:
            members[1] = ("../0000.mp4", members[1][1])
        with pytest.raises(EvalFormatError):
            verify_bundle(write(tmp_path, tar_of(members)), commitment=m.commitment())

    def test_a_manifest_other_than_the_committed_one_is_refused(self, tmp_path):
        committed = manifest(salt="22" * 32)
        other = manifest(salt="33" * 32)
        path = write(tmp_path, tar_of(members_of(other)))
        with pytest.raises(EvalFormatError, match="commitment"):
            verify_bundle(path, commitment=committed.commitment())

    def test_the_round_and_the_whole_file_hash_are_checked(self, tmp_path):
        m = manifest()
        path = write(tmp_path, tar_of(members_of(m)))
        with pytest.raises(EvalFormatError, match="round"):
            verify_bundle(path, commitment=m.commitment(), round_id=8)
        with pytest.raises(EvalFormatError, match="sha256 it was released with"):
            verify_bundle(path, commitment=m.commitment(), bundle_sha256="0" * 64)

    def test_not_a_tar_is_refused(self, tmp_path):
        with pytest.raises(EvalFormatError):
            verify_bundle(write(tmp_path, b"not a tar at all" * 100), commitment="sha256:" + "0" * 64)


# ---------------------------------------------------------------------------
# the release record
# ---------------------------------------------------------------------------


def release(m: Manifest, blob: bytes, **changes) -> dict:
    record = {"format": RELEASE_FORMAT, "round_id": m.round_id, "clip_count": m.clip_count,
              "commitment": m.commitment(), "committed_at": "2027-01-07T00:00:00Z",
              "bundle_sha256": hashlib.sha256(blob).hexdigest(), "bundle_bytes": len(blob),
              "released_at": "2027-01-08T02:00:00Z"}
    record.update(changes)
    return record


def sign(record: dict, keypair=API) -> str:
    return "0x" + bytes(keypair.sign(canonical_json(record))).hex()


def test_release_records_verify_only_for_their_signer_and_bytes():
    m = manifest()
    record = release(m, b"blob")
    signature = sign(record)
    assert verify_release(record, signature, API.ss58_address)
    assert not verify_release(record, signature, OTHER.ss58_address)
    assert not verify_release({**record, "bundle_bytes": 5}, signature, API.ss58_address)
    assert not verify_release(record, "not hex", API.ss58_address)
    check_release(record)
    with pytest.raises(EvalFormatError):
        check_release({**record, "extra": 1})


# ---------------------------------------------------------------------------
# the sync
# ---------------------------------------------------------------------------


class FakeApi(ValidatorApi):
    """Canned answers, as the owner's API would give them."""

    def __init__(self, round_id: int = 7):
        super().__init__("http://api.test", signer=None, api_hotkey=API.ss58_address)
        self.round_id = round_id
        self.objects: dict[str, bytes] = {}
        self.current = {"round_id": round_id, "now": "2027-01-07T09:00:00Z",
                        "eval_commitment": None}
        self.submissions: dict | ApiError = ApiError(425, "too_early", "")
        self.bundle: dict | ApiError = ApiError(425, "too_early", "")

    def round_current(self) -> dict:
        return dict(self.current)

    def validator_submissions(self, round_id: int) -> dict:
        if isinstance(self.submissions, ApiError):
            raise self.submissions
        return self.submissions

    def validator_eval_bundle(self, round_id: int) -> dict:
        if isinstance(self.bundle, ApiError):
            raise self.bundle
        return self.bundle

    def download(self, url, dest, *, max_bytes):
        blob = self.objects[url]
        if len(blob) > max_bytes:
            raise FetchError("larger than expected")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        return len(blob)

    def publish_model(self, hotkey: str, blob: bytes, *, signer=API, listed_sha: str | None = None):
        body = {"format": P.RECEIPT_FORMAT, "round_id": self.round_id, "hotkey": hotkey,
                "status": P.ACCEPTED, "weights_sha256": hashlib.sha256(blob).hexdigest(),
                "size_bytes": len(blob)}
        url = f"https://r2.test/frozen/{hotkey}?sig=secret"
        self.objects[url] = blob
        self.submissions = {"receipt_signer": API.ss58_address,
                            "settings": round_settings(self.round_id),
                            "past_winners": past_winners(self.round_id),
                            "blacklist": blacklist(self.round_id), "submissions": [{
            "hotkey": hotkey, "weights_sha256": listed_sha or body["weights_sha256"],
            "weights_url": url,
            "receipt": {"body": body, "signature": P.sign_receipt(body, signer)}}]}

    def publish_bundle(self, m: Manifest, blob: bytes, *, signer=API, **changes):
        record = release(m, blob, **changes)
        url = "https://r2.test/eval/bundle.tar?sig=secret"
        self.objects[url] = blob
        self.bundle = {"release": record, "signature": sign(record, signer),
                       "signer": API.ss58_address, "url": url}


def settings_document(**changes) -> dict:
    doc = {"submissions_open": True, "fee_alpha_rao": 10**9,
           "architectures": ["signet-shubert-byt5-v1"], "allowed_dtypes": ["F32", "BF16"],
           "max_model_bytes": 4 << 30, "max_parameters": 10**9,
           "payment_max_age_seconds": 7200, "upload_credential_ttl_seconds": 6 * 3600,
           "complete_grace_seconds": 1800, **DEFAULTS}
    doc.update(changes)
    return doc


def round_settings(round_id: int, *, signer=API, **changes) -> dict:
    body = {"format": P.ROUND_SETTINGS_FORMAT, "round_id": round_id, "version": 3,
            "effective_from": "2027-01-01T00:00:00Z", "settings": settings_document(**changes)}
    return {"body": body, "signature": P.sign_round_settings(body, signer)}


def past_winners(round_id: int, winners=(), *, signer=API) -> dict:
    from signet.evaldata.decision import PAST_WINNERS_FORMAT, sign_past_winners

    body = {"format": PAST_WINNERS_FORMAT, "round_id": round_id, "as_of": "2027-01-07T00:32:00Z",
            "winners": list(winners)}
    return {"body": body, "signature": sign_past_winners(body, signer)}


def blacklist(round_id: int, coldkeys=(), *, signer=API) -> dict:
    from signet.evaldata.blacklist import BLACKLIST_FORMAT, sign_blacklist

    body = {"format": BLACKLIST_FORMAT, "round_id": round_id, "as_of": "2027-01-07T00:32:00Z",
            "coldkeys": list(coldkeys)}
    return {"body": body, "signature": sign_blacklist(body, signer)}


@pytest.fixture
def setup(tmp_path):
    api = FakeApi()
    sync = Sync(api=api, state=tmp_path / "state", download=api.download)
    m = manifest()
    return api, sync, m, tar_of(members_of(m))


def status(sync, round_id=7):
    return json.loads((sync.state / f"rounds/{round_id:06d}/status.json").read_text())


class TestSync:
    def test_the_first_published_commitment_is_the_one_kept(self, setup):
        api, sync, m, _ = setup
        api.current = {"round_id": 8, "now": "2027-01-08T00:01:00Z", "eval_commitment": m.commitment()}
        sync.tick()
        api.current["eval_commitment"] = "sha256:" + "99" * 32
        sync.tick()
        assert sync.commitments.get(8) == {"commitment": m.commitment(),
                                           "first_seen": "2027-01-08T00:01:00Z"}

    def replaced_round(self, api, m, **changes):
        """Round 8 first seen as ``old``; then the API publishes ``m``'s commitment."""
        old = "sha256:" + "55" * 32
        api.current = {"round_id": 8, "now": "2027-01-08T00:01:00Z", "eval_commitment": old,
                       "closes_at": "2999-01-01T00:00:00Z"}
        return old, {**api.current, "now": "2027-01-08T05:00:00Z",
                     "eval_commitment": m.commitment(),
                     "eval_commitment_replaced": [{"commitment": old,
                                                   "committed_at": "2027-01-07T23:45:00Z",
                                                   "replaced_at": "2027-01-08T04:59:00Z"}],
                     **changes}

    def test_a_commitment_replaced_in_the_open_while_the_round_runs_is_taken(self, setup, caplog):
        api, sync, m, _ = setup
        old, after = self.replaced_round(api, m)
        sync.tick()
        api.current = after
        with caplog.at_level("WARNING"):
            sync.tick()
        assert sync.commitments.get(8) == {
            "commitment": m.commitment(), "first_seen": "2027-01-08T05:00:00Z",
            "replaced": [{"commitment": old, "first_seen": "2027-01-08T00:01:00Z",
                          "replaced_seen": "2027-01-08T05:00:00Z"}]}
        assert "replaced the evaluation data's commitment" in caplog.text
        sync.tick()                                              # seeing it again changes nothing
        assert len(sync.commitments.get(8)["replaced"]) == 1

    def test_a_change_the_api_does_not_list_as_a_replacement_is_refused(self, setup):
        api, sync, m, _ = setup
        old, after = self.replaced_round(api, m, eval_commitment_replaced=[])
        sync.tick()
        api.current = after
        sync.tick()
        assert sync.commitments.get(8)["commitment"] == old

    def test_a_replacement_that_names_another_commitment_is_refused(self, setup):
        api, sync, m, _ = setup
        old, after = self.replaced_round(api, m, eval_commitment_replaced=[
            {"commitment": "sha256:" + "66" * 32}, "junk", {"commitment": 7}])
        sync.tick()
        api.current = after
        sync.tick()
        assert sync.commitments.get(8)["commitment"] == old

    def test_a_replacement_first_seen_after_the_round_closed_is_refused(self, setup):
        api, sync, m, _ = setup
        old, after = self.replaced_round(api, m, closes_at="2020-01-01T00:00:00Z")
        sync.tick()
        api.current = after
        sync.tick()
        assert sync.commitments.get(8)["commitment"] == old

    def test_the_clips_of_a_replaced_round_are_checked_against_the_new_commitment(self, setup):
        api, sync, m, blob = setup
        log = CommitmentLog(sync.state / "eval-commitments.json")
        old = "sha256:" + "55" * 32
        log.record(7, old, seen_at="2027-01-07T00:00:10Z")
        log.record(7, m.commitment(), seen_at="2027-01-07T06:00:00Z", replaced=(old,),
                   still_open=True)
        api.publish_bundle(m, blob)
        sync.fetch_round(7)
        assert status(sync).get("eval")
        kept = json.loads((sync.state / "rounds/000007/release.json").read_text())
        assert kept["commitment_seen"]["replaced"][0]["commitment"] == old

    def test_the_clips_committed_before_a_replacement_are_refused(self, setup):
        api, sync, m, blob = setup
        log = CommitmentLog(sync.state / "eval-commitments.json")
        log.record(7, m.commitment(), seen_at="2027-01-07T00:00:10Z")
        log.record(7, "sha256:" + "77" * 32, seen_at="2027-01-07T06:00:00Z",
                   replaced=(m.commitment(),), still_open=True)
        api.publish_bundle(m, blob)                              # the data replaced, released anyway
        with pytest.raises(EvalFormatError, match="changed after models arrived"):
            sync.fetch_round(7)

    def test_models_then_clips(self, setup):
        api, sync, m, blob = setup
        assert sync.fetch_round(7) == {}                       # nothing out yet
        api.publish_model("5Hot", b"weights")
        sync.fetch_round(7)
        assert status(sync).get("models") and not status(sync).get("eval")
        api.publish_bundle(m, blob)
        sync.fetch_round(7)
        assert status(sync).get("eval")
        root = sync.state / "rounds/000007"
        assert (root / "models/5Hot.safetensors").read_bytes() == b"weights"
        assert (root / "eval/clips/0001.mp4").read_bytes() == clip_bytes(1)
        listed = json.loads((root / "submissions.json").read_text())
        assert "weights_url" not in json.dumps(listed)           # presigned links are not kept

    def test_a_release_not_signed_by_the_api_is_refused(self, setup):
        api, sync, m, blob = setup
        api.publish_bundle(m, blob, signer=OTHER)
        with pytest.raises(EvalFormatError, match="not signed"):
            sync.fetch_round(7)

    def test_a_bundle_other_than_the_published_commitment_is_refused(self, setup):
        api, sync, m, blob = setup
        CommitmentLog(sync.state / "eval-commitments.json").record(
            7, "sha256:" + "44" * 32, seen_at="2027-01-07T00:00:10Z")
        api.publish_bundle(m, blob)
        with pytest.raises(EvalFormatError, match="changed after models arrived"):
            sync.fetch_round(7)

    def test_a_corrupt_download_is_refused_and_removed(self, setup):
        api, sync, m, blob = setup
        api.publish_bundle(m, blob)
        api.objects[api.bundle["url"]] = blob[:-512] + b"\x01" * 512
        with pytest.raises(EvalFormatError):
            sync.fetch_round(7)
        assert not (sync.state / "rounds/000007/bundle.tar").exists()

    def test_a_model_that_does_not_match_its_receipt_is_refused(self, setup):
        api, sync, _, _ = setup
        api.publish_model("5Hot", b"weights")
        api.objects[api.submissions["submissions"][0]["weights_url"]] = b"WEIGHTS"
        with pytest.raises(EvalFormatError, match="does not match"):
            sync.fetch_round(7)

    def test_a_forged_receipt_is_refused(self, setup):
        api, sync, _, _ = setup
        api.publish_model("5Hot", b"weights", signer=OTHER)
        with pytest.raises(EvalFormatError, match="not signed"):
            sync.fetch_round(7)

    def test_a_void_round_stays_void(self, setup):
        api, sync, _, _ = setup
        api.bundle = ApiError(410, "round_void", "no evaluation data by 08:00")
        assert sync.fetch_round(7)["void"] is True
        api.bundle = ApiError(500, "boom", "")                 # never asked again
        assert sync.fetch_round(7)["void"] is True

    def test_the_paths_are_the_apis(self):
        assert path_validator_bundle(12) == "/api/v1/validator/rounds/12/eval-bundle"


# ---------------------------------------------------------------------------
# the download itself
# ---------------------------------------------------------------------------


def test_download_streams_and_refuses_a_body_longer_than_promised(tmp_path):
    from signet.common import http

    source = tmp_path / "source.bin"
    source.write_bytes(b"x" * 5000)
    dest = tmp_path / "out" / "copy.bin"
    local = ("file",)                     # a test-only scheme; validators fetch https only
    assert http.download(source.as_uri(), dest, max_bytes=5000, schemes=local) == 5000
    assert dest.read_bytes() == b"x" * 5000
    refused = tmp_path / "out" / "refused.bin"
    with pytest.raises(FetchError, match="larger"):
        http.download(source.as_uri(), refused, max_bytes=4999, schemes=local)
    assert not refused.exists() and not refused.with_name("refused.bin.part").exists()


@pytest.mark.parametrize("url", ["file:///etc/passwd", "http://r2.test/x", "ftp://host/x"])
def test_download_fetches_https_only(tmp_path, url):
    from signet.common import http

    with pytest.raises(FetchError, match="only https"):
        http.download(url, tmp_path / "x", max_bytes=10)
    assert not (tmp_path / "x").exists()


class TestRoundSettings:
    """The settings a round is scored with arrive signed with its models."""

    def sync_models(self, setup, settings):
        api, sync, _, _ = setup
        api.publish_model("5Miner", b"weights")
        api.submissions["settings"] = settings
        files = RoundFiles(sync.state, 7)
        fetch_models(api, files, download=api.download)
        return files

    def test_signed_settings_are_stored_for_scoring(self, setup):
        files = self.sync_models(setup, round_settings(7, burn_rate=0.2))
        stored = json.loads((files.dir / "settings.json").read_text())
        assert stored["version"] == 3 and stored["settings"]["burn_rate"] == 0.2
        assert P.verify_round_settings(stored["signed"]["body"], stored["signed"]["signature"],
                                       API.ss58_address)
        assert ScoringPolicy.load(files.dir).burn_rate == 0.2

    @pytest.mark.parametrize("bad, message", [
        (None, "no signed settings"),
        (round_settings(7, signer=chain.keypair_from_secret("//Mallory")), "not signed"),
        (round_settings(8), "round 8's"),
        (round_settings(7, burn_rate=3.0), "invalid"),
    ])
    def test_unsigned_foreign_or_invalid_settings_are_refused(self, setup, bad, message):
        with pytest.raises(EvalFormatError, match=message):
            self.sync_models(setup, bad)


class TestPastWinners:
    """Earlier rounds' winners arrive signed with the round's models."""

    WINNER = {"round_id": 6, "hotkey": "5Champion", "weights_sha256": "ab" * 32,
              "content_sha256": "cd" * 32}

    def sync_models(self, setup, doc):
        api, sync, _, _ = setup
        api.publish_model("5Miner", b"weights")
        api.submissions["past_winners"] = doc
        files = RoundFiles(sync.state, 7)
        fetch_models(api, files, download=api.download)
        return files

    def test_the_list_is_stored_and_scoring_reads_it(self, setup):
        from signet.evaluation.round import past_winners as read_past_winners

        files = self.sync_models(setup, past_winners(7, [self.WINNER]))
        found = read_past_winners(files)
        assert [(w.round_id, w.hotkey, w.weights_sha256, w.content_sha256) for w in found] == [
            (6, "5Champion", "ab" * 32, "cd" * 32)]

    @pytest.mark.parametrize("bad, message", [
        (None, "no signed past winners"),
        (past_winners(7, signer=chain.keypair_from_secret("//Mallory")), "not signed"),
        (past_winners(8), "round 8's"),
        (past_winners(7, [{**WINNER, "round_id": 7}]), "earlier round"),
        (past_winners(7, [{**WINNER, "weights_sha256": None}]), "weights_sha256"),
    ])
    def test_unsigned_foreign_or_malformed_lists_are_refused(self, setup, bad, message):
        with pytest.raises(EvalFormatError, match=message):
            self.sync_models(setup, bad)
        assert not (setup[1].state / "rounds/000007/submissions.json").exists()


class TestBlacklist:
    """The owner's coldkey blacklist arrives signed with the round's models."""

    BARRED = ["5Barred1", "5Barred2"]

    def sync_models(self, setup, doc):
        api, sync, _, _ = setup
        api.publish_model("5Miner", b"weights")
        api.submissions["blacklist"] = doc
        files = RoundFiles(sync.state, 7)
        fetch_models(api, files, download=api.download)
        return files

    def test_the_list_is_stored_and_scoring_reads_it(self, setup):
        from signet.evaluation.round import blacklist as read_blacklist

        files = self.sync_models(setup, blacklist(7, self.BARRED))
        assert read_blacklist(files) == frozenset(self.BARRED)
        stored = json.loads((files.dir / "blacklist.json").read_text())
        assert stored["signed"]["signer"] == API.ss58_address

    def test_a_round_synced_without_a_list_bars_nobody(self, setup):
        from signet.evaluation.round import blacklist as read_blacklist

        files = self.sync_models(setup, blacklist(7, self.BARRED))
        (files.dir / "blacklist.json").unlink()
        assert read_blacklist(files) == frozenset()

    @pytest.mark.parametrize("bad, message", [
        (None, "no signed coldkey blacklist"),
        (blacklist(7, signer=chain.keypair_from_secret("//Mallory")), "not signed"),
        (blacklist(8), "round 8's"),
        (blacklist(7, ["5B", "5A"]), "sorted"),
        (blacklist(7, ["5A", "5A"]), "once each"),
        (blacklist(7, [""]), "SS58"),
    ])
    def test_unsigned_foreign_or_malformed_lists_are_refused(self, setup, bad, message):
        with pytest.raises(EvalFormatError, match=message):
            self.sync_models(setup, bad)
        assert not (setup[1].state / "rounds/000007/submissions.json").exists()
