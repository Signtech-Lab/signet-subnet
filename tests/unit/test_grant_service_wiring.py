"""The grant service's concrete chain and mailbox, not the fakes.

`GrantService` is tested against in-memory doubles in `test_grants.py`, which is
the right way to test the policy. It is also how a real defect survived: the
concrete `SubtensorChain` was written against the v8 SDK (`subtensor.metagraph()`,
`subtensor.get_commitment()`), neither of which exists in the v11 SDK the rest of
the subnet reads through, so `signet owner grants` could not have served anybody.
Nothing caught it because nothing exercised the real class.

So this file tests the two adapters directly: that they speak the API the rest of
the package speaks, and that neither of them answers "nothing to do" when what
actually happened was a failure.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest

from signet.common.chain import ChainUnavailable
from signet.grants.service import ChainReader, Mailbox

ROOT = Path(__file__).resolve().parents[2]

#: boto3 is the `r2` extra, not part of the scoring environment: the layering
#: this repository keeps means a validator installs neither it nor its errors.
#: These tests are about the adapters that use it, so without it there is
#: nothing to check rather than something to fail.
pytest.importorskip("botocore")


def load_service_module():
    spec = importlib.util.spec_from_file_location(
        "signet_grant_service_script", ROOT / "scripts" / "grant_service.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_service_module()


def protocol_methods(protocol) -> dict[str, inspect.Signature]:
    return {
        name: inspect.signature(getattr(protocol, name))
        for name in vars(protocol)
        if not name.startswith("_") and callable(getattr(protocol, name))
    }


class TestTheAdaptersMatchWhatTheServiceAsksFor:
    """Structural, and by signature rather than by name alone: a `commitments()`
    that took a netuid would satisfy a name check and still not be callable by the
    service."""

    @pytest.mark.parametrize(
        ("protocol", "implementation"),
        [(ChainReader, "SubtensorChain"), (Mailbox, "R2Mailbox")],
        ids=["chain", "mailbox"],
    )
    def test_every_method_the_service_calls_exists_with_the_same_signature(
        self, protocol, implementation
    ):
        concrete = getattr(MODULE, implementation)
        expected = protocol_methods(protocol)
        assert expected, f"{protocol.__name__} declares no methods; the check is vacuous"
        for name, signature in expected.items():
            actual = getattr(concrete, name, None)
            assert actual is not None, f"{implementation} does not implement {name}()"
            assert inspect.signature(actual) == signature, (
                f"{implementation}.{name}() is {inspect.signature(actual)}, "
                f"but the service calls it as {signature}"
            )

    @pytest.mark.parametrize("gone", ["metagraph", "get_commitment"])
    def test_it_no_longer_calls_the_v8_methods_that_do_not_exist(self, gone):
        """Both were called by the previous implementation. Neither is on the v11
        `Subtensor`, and the subnet pins v11."""
        source = (ROOT / "scripts" / "grant_service.py").read_text(encoding="utf-8")
        assert f".{gone}(" not in source


class TestAChainFailureIsNotAnEmptyRound:
    def chain(self, subtensor):
        reader = object.__new__(MODULE.SubtensorChain)
        reader.netuid = 1
        reader.subtensor = subtensor
        reader._registered = set()
        return reader

    def test_a_read_failure_is_raised_not_reported_as_no_requests(self):
        """An empty mapping reads to the service as "nobody asked", and every
        waiting miner is told nothing is pending while the log shows a clean
        pass."""
        def boom(netuid):
            raise TimeoutError("no route to the chain")

        reader = self.chain(SimpleNamespace(subnets=SimpleNamespace(metagraph=boom)))
        with pytest.raises(ChainUnavailable) as caught:
            reader.commitments()
        assert "TimeoutError" in str(caught.value)

    def test_a_good_read_returns_the_payloads_and_the_registered_set(self):
        graph = SimpleNamespace(
            block=1,
            owner_hotkey="owner",
            neurons=[SimpleNamespace(uid=0, hotkey="alice")],
            commitments={0: SimpleNamespace(uid=0, hotkey="alice", block=1,
                                            data="signet-grant/1|k",
                                            encrypted=False, revealed=[])},
        )
        reader = self.chain(
            SimpleNamespace(subnets=SimpleNamespace(metagraph=lambda netuid: graph))
        )
        assert reader.commitments() == {"alice": "signet-grant/1|k"}
        assert reader.is_registered("alice")
        assert not reader.is_registered("bob")


class TestAMailboxFailureIsNotAnEmptyMailbox:
    def mailbox(self, client):
        box = object.__new__(MODULE.R2Mailbox)
        box.bucket = "signet-submissions"
        box.client = client
        return box

    def error(self, code: str):
        from botocore.exceptions import ClientError

        return ClientError({"Error": {"Code": code, "Message": code}}, "GetObject")

    def raising(self, exc):
        def get_object(Bucket, Key):  # noqa: N803, the boto3 signature
            raise exc

        return SimpleNamespace(get_object=get_object)

    def test_a_missing_marker_is_none(self):
        box = self.mailbox(self.raising(self.error("NoSuchKey")))
        assert box.get("grants/alice.bin.meta") is None

    def test_a_credential_failure_is_raised_not_read_as_no_marker(self):
        """The service reads this to decide whether a live grant already covers
        the request. None on an auth error means it mints again on every pass,
        each one invalidating the credential the miner is uploading with."""
        box = self.mailbox(self.raising(self.error("InvalidAccessKeyId")))
        with pytest.raises(Exception) as caught:
            box.get("grants/alice.bin.meta")
        assert "InvalidAccessKeyId" in str(caught.value)

    def test_a_transport_failure_is_raised_too(self):
        box = self.mailbox(self.raising(OSError("connection reset")))
        with pytest.raises(OSError):
            box.get("grants/alice.bin.meta")

    def test_a_present_marker_comes_back_verbatim(self):
        payload = b"\x01\x02marker"
        client = SimpleNamespace(
            get_object=lambda Bucket, Key: {"Body": SimpleNamespace(read=lambda: payload)}
        )
        assert self.mailbox(client).get("grants/alice.bin.meta") == payload


class TestAnIncompleteCredentialSaysWhichPieceIsMissing:
    """A grant is a temporary credential, so it is invalid without its session
    token, and the store answers that with `InvalidAccessKeyId` or
    `SignatureDoesNotMatch`. Neither names the missing piece, and the three
    variables that *are* set look complete, so the miner has nothing to go on.
    """

    def upload_module(self):
        spec = importlib.util.spec_from_file_location(
            "signet_upload_script", ROOT / "scripts" / "upload_submission.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def refusal(self, code: str):
        from botocore.exceptions import ClientError

        return ClientError({"Error": {"Code": code, "Message": code}}, "PutObject")

    @pytest.mark.parametrize("code", ["InvalidAccessKeyId", "SignatureDoesNotMatch"])
    def test_an_auth_refusal_with_no_session_token_names_it(self, code, monkeypatch):
        monkeypatch.delenv("SIGNET_R2_SESSION_TOKEN", raising=False)
        message = self.upload_module().upload_failure(self.refusal(code), "a/b/c.bin")
        assert "SIGNET_R2_SESSION_TOKEN is not set" in message
        assert "signet miner fetch" in message
        assert code in message, "the store's own error must still be reported"

    def test_it_does_not_blame_the_token_when_the_token_is_set(self, monkeypatch):
        """Guessing over the evidence is worse than not guessing: with the token
        present the cause is something else, and this must not send the reader
        after it."""
        monkeypatch.setenv("SIGNET_R2_SESSION_TOKEN", "a-real-token")
        message = self.upload_module().upload_failure(
            self.refusal("SignatureDoesNotMatch"), "a/b/c.bin"
        )
        assert "SIGNET_R2_SESSION_TOKEN is not set" not in message
        assert "SignatureDoesNotMatch" in message

    def test_a_prefix_refusal_points_at_the_prefix(self, monkeypatch):
        monkeypatch.setenv("SIGNET_R2_SESSION_TOKEN", "a-real-token")
        message = self.upload_module().upload_failure(
            self.refusal("AccessDenied"), "5Somebody/asl/v1/w.bin"
        )
        assert "own prefix" in message

    def test_an_unrelated_failure_is_reported_as_itself(self, monkeypatch):
        monkeypatch.delenv("SIGNET_R2_SESSION_TOKEN", raising=False)
        message = self.upload_module().upload_failure(
            OSError("connection reset by peer"), "a/b/c.bin"
        )
        assert "connection reset by peer" in message
        assert "SESSION_TOKEN" not in message
