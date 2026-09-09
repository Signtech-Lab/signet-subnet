"""Upload grants: the crypto, the protocol, and who can open what.

The thing being tested is an access-control mechanism, so most of these are
about what must *not* work: a grant opened by the wrong key, a request that
does not fit the chain field, a credential scoped to somebody else's prefix, a
grant that has expired, a deregistered hotkey still being served.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from signet.grants.protocol import (
    GRANT_MAGIC,
    MAX_REQUEST_BYTES,
    Grant,
    GrantError,
    GrantRequest,
    new_keypair,
    open_grant,
    seal_grant,
)
from signet.grants.service import GrantService


def a_grant(**overrides) -> Grant:
    fields = {
        "hotkey": "5FHneW46...alice",
        "bucket": "signet-submissions",
        "prefix": "5FHneW46...alice/",
        "endpoint": "https://acct.r2.cloudflarestorage.com",
        "access_key_id": "AKID",
        "secret_access_key": "SECRET",
        "session_token": "TOKEN",
        "expires_at": (datetime.now(UTC) + timedelta(hours=6)).isoformat(),
    }
    fields.update(overrides)
    return Grant(**fields)


# ---------------------------------------------------------------------------
# The request that goes on chain
# ---------------------------------------------------------------------------

class TestRequest:
    def test_a_request_round_trips(self):
        public, _private = new_keypair()
        payload = GrantRequest(public_key=public).encode()
        assert GrantRequest.decode(payload).public_key == public

    def test_a_request_fits_the_chain_field(self):
        """It shares the 128-byte commitment slot with the manifest, which the
        miner writes into the same place once the upload is done."""
        public, _ = new_keypair()
        assert len(GrantRequest(public_key=public).encode().encode()) <= MAX_REQUEST_BYTES

    def test_a_manifest_commitment_is_not_mistaken_for_a_request(self):
        """A grant service iterates every commitment on the subnet, and most of
        them are manifests. Parsing has to fail cheaply rather than throw."""
        from signet.common.commitments import Commitment

        manifest = Commitment(digest="a" * 64, uri="https://models.signtech.ai/x/m.json")
        with pytest.raises(GrantError, match="not a signet grant request"):
            GrantRequest.decode(manifest.encode())

    def test_a_malformed_key_is_refused(self):
        with pytest.raises(GrantError):
            GrantRequest.decode(f"{GRANT_MAGIC}|tooshort")
        with pytest.raises(GrantError):
            GrantRequest(public_key=b"\x01" * 31)


# ---------------------------------------------------------------------------
# Sealing
# ---------------------------------------------------------------------------

class TestSealing:
    def test_the_requester_can_open_its_own_grant(self):
        public, private = new_keypair()
        grant = a_grant()
        assert open_grant(seal_grant(grant, public), private).to_dict() == grant.to_dict()

    def test_nobody_else_can_open_it(self):
        """The whole point: the mailbox is public, so the ciphertext is the only
        thing standing between a passer-by and a write credential."""
        public, _mine = new_keypair()
        _other_public, other_private = new_keypair()
        sealed = seal_grant(a_grant(), public)
        with pytest.raises(GrantError, match="did not authenticate"):
            open_grant(sealed, other_private)

    def test_a_tampered_grant_does_not_open(self):
        public, private = new_keypair()
        sealed = bytearray(seal_grant(a_grant(), public))
        sealed[-1] ^= 0x01
        with pytest.raises(GrantError, match="did not authenticate"):
            open_grant(bytes(sealed), private)

    def test_swapping_the_ephemeral_key_does_not_open(self):
        """The ephemeral public key is bound by the key derivation, not merely
        carried in front of the ciphertext: it goes into the HKDF salt, so
        substituting it derives a different key and the tag stops matching. It
        is also passed as associated data, which is belt-and-braces; removing
        that alone does not weaken this, as the derivation already covers it."""
        public, private = new_keypair()
        sealed = bytearray(seal_grant(a_grant(), public))
        other, _ = new_keypair()
        sealed[:32] = other
        with pytest.raises(GrantError):
            open_grant(bytes(sealed), private)

    def test_two_seals_of_the_same_grant_differ(self):
        """A fresh ephemeral key each time, so the ciphertext leaks nothing by
        repetition and the sender stays anonymous."""
        public, _ = new_keypair()
        grant = a_grant()
        assert seal_grant(grant, public) != seal_grant(grant, public)

    def test_a_truncated_grant_is_refused_rather_than_indexed(self):
        public, private = new_keypair()
        with pytest.raises(GrantError, match="too short"):
            open_grant(seal_grant(a_grant(), public)[:40], private)


# ---------------------------------------------------------------------------
# The grant itself
# ---------------------------------------------------------------------------

class TestGrant:
    def test_a_prefix_must_be_a_prefix(self):
        """Without the trailing slash, `alice/` also matches `alice-evil/`."""
        with pytest.raises(GrantError, match="slash-terminated"):
            a_grant(prefix="5FHneW46...alice")

    def test_the_endpoint_must_be_https(self):
        with pytest.raises(GrantError, match="https"):
            a_grant(endpoint="http://acct.r2.cloudflarestorage.com")

    def test_an_expiry_without_a_timezone_is_refused(self):
        """`2026-01-01T00:00:00` is ambiguous by six hours in either direction,
        which is most of a grant's life."""
        with pytest.raises(GrantError, match="UTC offset"):
            a_grant(expires_at="2099-01-01T00:00:00")

    def test_expiry_is_reported(self):
        assert a_grant(expires_at="2000-01-01T00:00:00+00:00").expired()
        assert not a_grant().expired()


# ---------------------------------------------------------------------------
# The service
#
# The chain and Cloudflare are the parts a test cannot exercise, so they are the
# parts that are substitutable. Everything between them is the real thing.
# ---------------------------------------------------------------------------

class FakeChain:
    def __init__(self, commitments, registered=None):
        self._commitments = dict(commitments)
        self._registered = set(registered if registered is not None else commitments)

    def commitments(self):
        return dict(self._commitments)

    def is_registered(self, hotkey):
        return hotkey in self._registered


class FakeMinter:
    def __init__(self):
        self.calls = []

    def mint(self, prefix, ttl):
        self.calls.append((prefix, ttl))
        return (f"AKID{len(self.calls)}", f"SECRET{len(self.calls)}", f"TOKEN{len(self.calls)}")


class FakeMailbox:
    def __init__(self):
        self.objects = {}

    def put(self, key, payload):
        self.objects[key] = payload

    def get(self, key):
        return self.objects.get(key)


def a_service(chain, minter=None, mailbox=None) -> tuple[GrantService, FakeMinter, FakeMailbox]:
    minter = minter or FakeMinter()
    mailbox = mailbox or FakeMailbox()
    service = GrantService(
        chain=chain, minter=minter, mailbox=mailbox,
        bucket="signet-submissions",
        endpoint="https://acct.r2.cloudflarestorage.com",
    )
    return service, minter, mailbox


class TestService:
    def test_a_request_becomes_a_grant_the_miner_can_open(self):
        public, private = new_keypair()
        service, minter, mailbox = a_service(
            FakeChain({"alice": GrantRequest(public_key=public).encode()})
        )
        assert service.run_once() == {"alice": "granted"}

        grant = open_grant(mailbox.objects["grants/alice.bin"], private)
        assert grant.hotkey == "alice"
        assert grant.prefix == "alice/"
        assert grant.access_key_id == "AKID1"
        assert not grant.expired()
        assert minter.calls == [("alice/", service.ttl)]

    def test_a_grant_is_scoped_to_the_requesting_hotkey_and_no_other(self):
        """The property the whole mechanism exists for: a miner with a valid
        credential still cannot write over another miner's submission."""
        keys = {name: new_keypair() for name in ("alice", "bob")}
        service, minter, mailbox = a_service(FakeChain(
            {name: GrantRequest(public_key=pub).encode() for name, (pub, _) in keys.items()}
        ))
        service.run_once()

        for name, (_pub, private) in keys.items():
            grant = open_grant(mailbox.objects[f"grants/{name}.bin"], private)
            assert grant.prefix == f"{name}/"
        assert sorted(p for p, _ in minter.calls) == ["alice/", "bob/"]

    def test_one_miner_cannot_open_another_miners_mailbox(self):
        """Every grant sits in the same public bucket."""
        (alice_pub, _), (_bob_pub, bob_private) = new_keypair(), new_keypair()
        service, _minter, mailbox = a_service(
            FakeChain({"alice": GrantRequest(public_key=alice_pub).encode()})
        )
        service.run_once()
        with pytest.raises(GrantError):
            open_grant(mailbox.objects["grants/alice.bin"], bob_private)

    def test_a_deregistered_hotkey_is_not_served(self):
        """A commitment outlives the registration that made it. Minting for one
        hands write access to a prefix nobody is accountable for."""
        public, _ = new_keypair()
        service, minter, mailbox = a_service(
            FakeChain({"ghost": GrantRequest(public_key=public).encode()}, registered=[])
        )
        assert service.run_once() == {"ghost": "skipped: not registered"}
        assert minter.calls == []
        assert mailbox.objects == {}

    def test_manifests_and_foreign_commitments_are_ignored(self):
        from signet.common.commitments import Commitment

        public, _ = new_keypair()
        service, minter, _mailbox = a_service(FakeChain({
            "alice": GrantRequest(public_key=public).encode(),
            "bob": Commitment(digest="b" * 64, uri="https://models.signtech.ai/b/m.json").encode(),
            "carol": "some other subnet's payload",
        }))
        assert service.run_once() == {"alice": "granted"}
        assert [p for p, _ in minter.calls] == ["alice/"]

    def test_running_twice_does_not_mint_twice(self):
        """The service is a loop. Re-minting every pass would churn credentials
        and hand a miner a new key while it was still uploading with the old."""
        public, _ = new_keypair()
        service, minter, _mailbox = a_service(
            FakeChain({"alice": GrantRequest(public_key=public).encode()})
        )
        assert service.run_once() == {"alice": "granted"}
        assert service.run_once() == {"alice": "unchanged"}
        assert len(minter.calls) == 1

    def test_a_new_request_key_mints_a_new_grant(self):
        """How a miner rotates after a leak: commit a fresh public key."""
        first, _ = new_keypair()
        chain = FakeChain({"alice": GrantRequest(public_key=first).encode()})
        service, minter, mailbox = a_service(chain)
        service.run_once()

        second, second_private = new_keypair()
        chain._commitments["alice"] = GrantRequest(public_key=second).encode()
        assert service.run_once() == {"alice": "granted"}
        assert len(minter.calls) == 2
        assert open_grant(mailbox.objects["grants/alice.bin"], second_private).access_key_id == "AKID2"

    def test_an_expiring_grant_is_reissued_before_it_lapses(self):
        public, _ = new_keypair()
        service, minter, _mailbox = a_service(
            FakeChain({"alice": GrantRequest(public_key=public).encode()})
        )
        service.run_once()
        # Just inside the grant's life, but past the renewal margin.
        later = datetime.now(UTC) + service.ttl - timedelta(minutes=1)
        assert service.run_once(now=later) == {"alice": "granted"}
        assert len(minter.calls) == 2

    def test_one_miners_failure_does_not_stop_the_others(self):
        class HalfBrokenMinter(FakeMinter):
            def mint(self, prefix, ttl):
                if prefix == "alice/":
                    raise RuntimeError("cloudflare said no")
                return super().mint(prefix, ttl)

        keys = {name: new_keypair() for name in ("alice", "bob")}
        service, _minter, mailbox = a_service(
            FakeChain({n: GrantRequest(public_key=p).encode() for n, (p, _) in keys.items()}),
            minter=HalfBrokenMinter(),
        )
        outcome = service.run_once()
        assert outcome["alice"].startswith("failed: RuntimeError")
        assert outcome["bob"] == "granted"
        assert "grants/bob.bin" in mailbox.objects
        assert "grants/alice.bin" not in mailbox.objects


# ---------------------------------------------------------------------------
# The Cloudflare call
#
# The request body is the security boundary: if the prefix restriction is not
# in it, every grant is write access to the whole store.
# ---------------------------------------------------------------------------

class TestCloudflareMinter:
    def _minter(self):
        from signet.grants.cloudflare import CloudflareMinter

        return CloudflareMinter(
            account_id="acct", parent_access_key_id="parent",
            api_token="management-token", bucket="signet-submissions",
        )

    def test_the_request_restricts_the_credential_to_one_prefix(self, monkeypatch):
        import json as _json
        import urllib.request

        from signet.grants import cloudflare

        seen = {}

        class Response:
            def read(self):
                return _json.dumps({
                    "success": True,
                    "result": {"accessKeyId": "A", "secretAccessKey": "S", "sessionToken": "T"},
                }).encode()

            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_urlopen(request, timeout=None):
            seen["url"] = request.full_url
            seen["body"] = _json.loads(request.data)
            seen["auth"] = request.headers.get("Authorization")
            return Response()

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        assert self._minter().mint("alice/", timedelta(hours=6)) == ("A", "S", "T")

        assert seen["body"]["prefixes"] == ["alice/"], (
            "without the prefix restriction every grant writes the whole store"
        )
        assert seen["body"]["bucket"] == "signet-submissions"
        assert seen["body"]["permission"] == "object-read-write"
        assert seen["body"]["ttlSeconds"] == 6 * 3600
        assert seen["auth"] == "Bearer management-token"
        assert cloudflare.API in seen["url"]

    def test_a_refusal_does_not_echo_the_response_body(self, monkeypatch):
        """The call carries the management token, and this message goes to a log."""
        import urllib.error
        import urllib.request

        from signet.grants.cloudflare import MintError

        def fake_urlopen(request, timeout=None):
            raise urllib.error.HTTPError(
                request.full_url, 403, "Forbidden", {},
                __import__("io").BytesIO(b'{"secret":"management-token"}'),
            )

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        with pytest.raises(MintError) as caught:
            self._minter().mint("alice/", timedelta(hours=1))
        assert "management-token" not in str(caught.value)
        assert "HTTP 403" in str(caught.value)

    def test_an_unsuccessful_payload_is_an_error_not_a_credential(self, monkeypatch):
        import json as _json
        import urllib.request

        from signet.grants.cloudflare import MintError

        class Response:
            def read(self):
                return _json.dumps(
                    {"success": False, "errors": [{"message": "parent key revoked"}]}
                ).encode()

            def __enter__(self): return self
            def __exit__(self, *a): return False

        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Response())
        with pytest.raises(MintError, match="parent key revoked"):
            self._minter().mint("alice/", timedelta(hours=1))
