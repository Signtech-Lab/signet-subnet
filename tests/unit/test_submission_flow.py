"""`signet miner submit`, end to end against fakes.

The order of steps is where a miner's money is, so that is what is tested: what
gets paid, when, and how many times. The fake API keeps the real API's slot
rules (one per hotkey per round, re-grant only for the same file) and the fake
chain counts payments.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from signet.common import chain
from signet.submission import miner_flow as F
from signet.submission import protocol as P
from signet.submission.architecture import spec_from_layout
from signet.submission.client import ApiClient, ApiError
from signet.submission.payment import PaymentRef
from signet.submission.safetensors import read_layout
from tests.unit.test_submission import safetensors_bytes, settings_doc

HOTKEY, COLDKEY, API_HOTKEY = "5MinerHot", "5MinerCold", "5ApiHot"
NOW = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)


def iso(moment: datetime) -> str:
    return moment.isoformat()


class FakeApi:
    def __init__(self, spec, *, closes_at=NOW + timedelta(hours=12), **settings):
        self.spec = spec
        self.settings = settings_doc(**settings)
        self.closes_at = closes_at
        self.slot = None
        self.coldkey_used_by = None
        self.blacklisted = False
        self.registered = True
        self.fee_scheduled = []
        self.refuse_upload = []      # error codes to raise, in order
        self.decision = P.ACCEPTED
        self.calls = []

    api_hotkey = API_HOTKEY

    def info(self):
        return {"api_hotkey": API_HOTKEY, "netuid": getattr(self, "netuid", 93),
                "network": getattr(self, "info_network", "test")}

    def round_current(self):
        return {"round_id": 5, "opens_at": iso(self.closes_at - timedelta(days=1)),
                "closes_at": iso(self.closes_at), "submissions_open": True,
                "settings": self.settings}

    def architecture(self, arch_id):
        return {"spec": self.spec.to_dict(), "sha256": self.spec.sha256}

    def eligibility(self):
        return {
            "round_id": 5, "hotkey": HOTKEY, "coldkey": COLDKEY, "registered": self.registered,
            "submission": self.slot, "coldkey_used_by": self.coldkey_used_by,
            "blacklisted": self.blacklisted,
            "fee": {"alpha_rao": self.settings["fee_alpha_rao"], "settings_version": 1},
            "fee_scheduled": self.fee_scheduled,
            "payment_max_age_seconds": self.settings["payment_max_age_seconds"],
        }

    def request_upload(self, request: P.UploadRequest):
        self.calls.append(("upload", request))
        if self.refuse_upload:
            code = self.refuse_upload.pop(0)
            raise ApiError(409, code, "refused by the fake")
        if self.slot is None:
            self.slot = {"round_id": 5, "hotkey": HOTKEY, "status": P.GRANTED,
                         "architecture": request.architecture,
                         "weights_sha256": request.weights_sha256,
                         "size_bytes": request.size_bytes, "payment": request.payment.to_dict(),
                         "alpha_paid_rao": self.settings["fee_alpha_rao"], "reason": None}
        else:
            assert self.slot["status"] == P.GRANTED
            assert self.slot["weights_sha256"] == request.weights_sha256
        grant = P.UploadGrant(5, "bucket", "https://r2.example", P.upload_key(5, HOTKEY),
                              "id", "secret", "token", iso(self.closes_at))
        return {"submission": self.slot, "grant": grant.to_dict()}

    def complete(self, request):
        self.calls.append(("complete", request))
        self.slot = {**self.slot, "status": P.UPLOADED}
        return {"submission": self.slot}

    def my_submission(self, round_id):
        self.slot = {**self.slot, "status": self.decision}
        return self.slot


def burn_events(coldkey, hotkey, alpha_rao, netuid, index):
    """A successful burn_alpha extrinsic's events, in the SDK's shape."""
    def event(module, name, attributes=()):
        return {"extrinsic_idx": index,
                "event": {"module_id": module, "event_id": name, "attributes": attributes}}
    return [event("SubtensorModule", "AlphaBurned", (coldkey, hotkey, alpha_rao, netuid)),
            event("System", "ExtrinsicSuccess")]


class FakeChain:
    """Counts burns that land. ``outcome`` scripts the next sends: "ok", or
    "unknown-landed" (lands, the answer is lost), "unknown-lost" (never lands,
    no answer), "interrupted" (lands, the process is killed while waiting),
    "refused" (the chain refuses it)."""

    def __init__(self, stake=10**12):
        self.stake = stake
        self.payments = []
        self.head = 9_700_000
        self.blocks = {}
        self.outcome = []

    @staticmethod
    def hash_of(number):
        return "0x" + f"{number:064x}"

    def install(self, monkeypatch):
        monkeypatch.setattr(chain, "stake_alpha_rao", lambda st, **kw: self.stake)
        monkeypatch.setattr(chain, "fee_burn_call", lambda **kw: ("call", kw))
        monkeypatch.setattr(chain, "current_block", lambda st: self.head)
        monkeypatch.setattr(chain, "finalized_block", lambda st: self.head)
        monkeypatch.setattr(chain, "block_events", lambda st, n: self.blocks.get(n, []))
        monkeypatch.setattr(chain, "block_hash", lambda st, n: self.hash_of(n))

        def submit(st, wallet, call):
            outcome = self.outcome.pop(0) if self.outcome else "ok"
            if outcome == "refused":
                raise chain.ChainCallFailed("refused by the fake")
            if outcome == "unknown-lost":
                raise chain.ChainCallOutcomeUnknown("the connection dropped before it was sent")
            self.head += 2
            terms = call[1]
            self.blocks[self.head] = burn_events(COLDKEY, terms["hotkey"], terms["alpha_rao"],
                                                 terms["netuid"], index=3)
            self.payments.append(call)
            if outcome == "unknown-landed":
                raise chain.ChainCallOutcomeUnknown("the connection dropped while waiting")
            if outcome == "interrupted":
                raise KeyboardInterrupt
            return self.head, self.hash_of(self.head), 3

        monkeypatch.setattr(chain, "submit_coldkey_call", submit)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SIGNET_STATE_DIR", str(tmp_path / "state"))
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(safetensors_bytes())
    spec = spec_from_layout("tiny-v1", "test", read_layout(weights))
    api = FakeApi(spec)
    fake_chain = FakeChain()
    fake_chain.install(monkeypatch)
    uploads = []
    said = []
    clock = [NOW.timestamp()]
    deps = F.Deps(
        api=api, connect_chain=lambda network: object(),
        upload=lambda path, grant: uploads.append(grant.key),
        confirm=lambda question: True, say=said.append,
        now=lambda: clock[0], sleep=lambda seconds: None, network="test",
    )
    wallet = F.Wallet(hotkey=HOTKEY, coldkey=COLDKEY, signer=None, chain_wallet=None)
    return {"api": api, "chain": fake_chain, "deps": deps, "wallet": wallet,
            "weights": weights, "uploads": uploads, "said": said, "clock": clock}


def run(env, **kwargs):
    options = {"architecture": None, "source_hotkey": None, "payment_override": None,
               "wait_seconds": 60}
    options.update(kwargs)
    return F.submit(deps=env["deps"], wallet=env["wallet"], weights=env["weights"], **options)


class TestSubmit:
    def test_a_submission_pays_once_uploads_once_and_waits_for_the_decision(self, env):
        view = run(env)
        assert view["status"] == P.ACCEPTED
        assert len(env["chain"].payments) == 1
        assert env["uploads"] == [P.upload_key(5, HOTKEY)]
        kinds = [kind for kind, _ in env["api"].calls]
        assert kinds == ["upload", "complete"]

    def test_the_fee_is_burned_from_the_mining_hotkeys_stake_by_default(self, env):
        run(env)
        _, terms = env["chain"].payments[0]
        assert terms == {"netuid": 93, "hotkey": HOTKEY,
                         "alpha_rao": env["api"].settings["fee_alpha_rao"]}
        assert any("burned" in line for line in env["said"])

    def test_stake_on_another_hotkey_can_pay(self, env):
        run(env, source_hotkey="5OtherHot")
        _, terms = env["chain"].payments[0]
        assert terms["hotkey"] == "5OtherHot"

    def test_a_file_the_api_would_refuse_is_never_paid_for(self, env):
        env["weights"].write_bytes(safetensors_bytes({"other": ("F32", (3,))}))
        with pytest.raises(F.Refused, match="nothing was paid"):
            run(env)
        assert env["chain"].payments == [] and env["api"].calls == []

    def test_a_dtype_the_round_does_not_allow_is_never_paid_for(self, env):
        env["api"].settings["allowed_dtypes"] = ["F16"]
        with pytest.raises(F.Refused, match="dtype_not_allowed"):
            run(env)
        assert env["chain"].payments == []

    def test_a_rerun_after_an_interrupted_upload_resumes_without_paying(self, env):
        env["deps"].upload = lambda path, grant: (_ for _ in ()).throw(OSError("network down"))
        with pytest.raises(OSError):
            run(env)
        assert len(env["chain"].payments) == 1
        env["deps"].upload = lambda path, grant: env["uploads"].append(grant.key)
        view = run(env)
        assert view["status"] == P.ACCEPTED
        assert len(env["chain"].payments) == 1, "the slot was resumed, not paid for again"

    def test_a_slot_granted_for_another_file_is_not_paid_for_again(self, env):
        run(env)
        env["api"].slot = {**env["api"].slot, "status": P.GRANTED, "weights_sha256": "00" * 32}
        with pytest.raises(F.Refused, match="different file"):
            run(env)
        assert len(env["chain"].payments) == 1

    def test_one_submission_per_hotkey_per_round(self, env):
        run(env)
        with pytest.raises(F.Refused, match="already submitted"):
            run(env)
        assert len(env["chain"].payments) == 1

    def test_one_hotkey_per_coldkey_per_round(self, env):
        env["api"].coldkey_used_by = "5AnotherHotkey"
        with pytest.raises(F.Refused, match="one hotkey per coldkey"):
            run(env)
        assert env["chain"].payments == []

    def test_a_blacklisted_coldkey_pays_nothing(self, env):
        env["api"].blacklisted = True
        with pytest.raises(F.Refused, match="on the subnet owner's blacklist"):
            run(env)
        assert env["chain"].payments == []
        assert not [c for c in env["api"].calls if c[0] == "upload"]

    def test_an_unregistered_hotkey_pays_nothing(self, env):
        env["api"].registered = False
        with pytest.raises(F.Refused, match="not registered"):
            run(env)
        assert env["chain"].payments == []

    def test_no_payment_inside_the_fee_change_window(self, env):
        soon = NOW + timedelta(minutes=5)
        env["api"].fee_scheduled = [{"alpha_rao": 5_000_000_000, "effective_from": iso(soon),
                                     "settings_version": 2}]
        with pytest.raises(F.Refused, match="fee changes"):
            run(env)
        assert env["chain"].payments == []

    def test_a_scheduled_change_far_off_does_not_block(self, env):
        later = NOW + timedelta(hours=2)
        env["api"].fee_scheduled = [{"alpha_rao": 5_000_000_000, "effective_from": iso(later),
                                     "settings_version": 2}]
        assert run(env)["status"] == P.ACCEPTED

    def test_no_payment_when_the_round_is_about_to_close(self, env):
        env["api"].closes_at = NOW + timedelta(minutes=10)
        with pytest.raises(F.Refused, match="too little time"):
            run(env)
        assert env["chain"].payments == []

    def test_not_enough_stake_pays_nothing(self, env):
        env["chain"].stake = 1
        with pytest.raises(F.Refused, match="Nothing was paid"):
            run(env)
        assert env["chain"].payments == []

    def test_a_payment_the_api_refused_is_reused_not_repaid(self, env):
        env["api"].refuse_upload = ["coldkey_used"]
        with pytest.raises(F.Refused, match="is saved"):
            run(env)
        assert len(env["chain"].payments) == 1
        view = run(env)
        assert view["status"] == P.ACCEPTED
        assert len(env["chain"].payments) == 1, "the saved payment was reused"
        first, second = (req.payment for kind, req in env["api"].calls if kind == "upload")
        assert first == second

    @pytest.mark.parametrize("code", ["payment_used", "wrong_payer", "underpaid"])
    def test_a_payment_the_api_can_never_accept_is_not_offered_again(self, env, code):
        env["api"].refuse_upload = [code]
        with pytest.raises(F.Refused, match="cannot pay for a submission"):
            run(env)
        from signet.submission.state import unused_payments

        assert unused_payments(COLDKEY, max_age_seconds=10**9, now=time.time()) == []
        run(env)
        assert len(env["chain"].payments) == 2, "the next run paid afresh"

    def test_the_fee_is_paid_on_the_miners_network_not_the_apis(self, env):
        seen = []
        env["deps"].connect_chain = lambda network: seen.append(network) or object()
        env["deps"].network = "finney"                  # the API says "test"
        with pytest.raises(F.Refused, match="pass --network test"):
            run(env)
        assert env["chain"].payments == [] and seen == []
        env["api"].info_network = "wss://node.example:443"   # a URL: not comparable
        run(env)
        assert seen == ["finney"]

    def test_a_used_payment_is_not_reused(self, env):
        run(env)
        from signet.submission.state import unused_payments

        assert unused_payments(COLDKEY, max_age_seconds=10**9, now=time.time()) == []

    def test_an_old_saved_payment_is_not_reused(self, env):
        env["api"].refuse_upload = ["coldkey_used"]
        with pytest.raises(F.Refused):
            run(env)
        env["clock"][0] += 7200  # the API's payment_max_age_seconds
        run(env)
        assert len(env["chain"].payments) == 2

    def test_the_api_not_yet_seeing_finality_is_retried(self, env):
        env["api"].refuse_upload = ["payment_not_finalized", "payment_not_finalized"]
        assert run(env)["status"] == P.ACCEPTED
        assert len(env["chain"].payments) == 1

    def test_a_given_payment_is_used_as_is(self, env):
        given = PaymentRef(9_600_000, "0x" + "aa" * 32, 7)
        run(env, payment_override=given)
        assert env["chain"].payments == []
        request = next(req for kind, req in env["api"].calls if kind == "upload")
        assert request.payment == given

    # -- a burn whose outcome the CLI never learned is never paid for twice

    def test_a_burn_with_a_lost_answer_is_found_on_chain_not_paid_again(self, env):
        env["chain"].outcome = ["unknown-landed"]
        with pytest.raises(F.Refused, match="whether it landed is unknown") as caught:
            run(env)
        assert "nothing was paid" not in str(caught.value)
        assert len(env["chain"].payments) == 1
        assert run(env)["status"] == P.ACCEPTED
        assert len(env["chain"].payments) == 1, "the landed burn was found and used"
        assert any("found it" in line for line in env["said"])
        request = next(req for kind, req in env["api"].calls if kind == "upload")
        assert request.payment.block_number == env["chain"].head

    def test_a_burn_interrupted_while_waiting_is_found_too(self, env):
        env["chain"].outcome = ["interrupted"]
        with pytest.raises(KeyboardInterrupt):
            run(env)
        assert run(env)["status"] == P.ACCEPTED
        assert len(env["chain"].payments) == 1

    def test_a_burn_that_never_landed_is_waited_out_then_paid_once(self, env):
        env["chain"].outcome = ["unknown-lost"]
        with pytest.raises(F.Refused, match="unknown"):
            run(env)
        with pytest.raises(F.Refused, match="may still land"):
            run(env)
        assert env["chain"].payments == [] and env["api"].calls == []
        env["chain"].head += chain.BURN_ERA_BLOCKS + F.PENDING_SCAN_MARGIN_BLOCKS
        assert run(env)["status"] == P.ACCEPTED
        assert len(env["chain"].payments) == 1
        assert any("never landed" in line for line in env["said"])

    def test_a_burn_the_chain_refused_is_not_waited_for(self, env):
        env["chain"].outcome = ["refused"]
        with pytest.raises(F.Refused, match="nothing was burned"):
            run(env)
        assert run(env)["status"] == P.ACCEPTED
        assert len(env["chain"].payments) == 1

    def test_a_burn_of_another_coldkey_is_not_taken_for_ours(self, env):
        env["chain"].outcome = ["unknown-lost"]
        with pytest.raises(F.Refused):
            run(env)
        fee = env["api"].settings["fee_alpha_rao"]
        env["chain"].blocks[env["chain"].head + 1] = burn_events("5SomeoneElse", HOTKEY, fee, 93, 1)
        env["chain"].head += chain.BURN_ERA_BLOCKS + F.PENDING_SCAN_MARGIN_BLOCKS
        run(env)
        assert len(env["chain"].payments) == 1, "paid afresh: the other burn is not ours"

    def test_a_saved_payment_is_offered_only_on_its_own_subnet(self, env):
        env["api"].refuse_upload = ["coldkey_used"]
        with pytest.raises(F.Refused, match="is saved"):
            run(env)
        env["api"].netuid = 94
        run(env)
        assert len(env["chain"].payments) == 2, "a burn on subnet 93 cannot pay on 94"

    def test_a_short_payment_age_still_allows_reuse(self, env):
        env["api"].settings["payment_max_age_seconds"] = 300
        env["api"].refuse_upload = ["coldkey_used"]
        with pytest.raises(F.Refused, match="is saved"):
            run(env)
        run(env)
        assert len(env["chain"].payments) == 1

    def test_an_architecture_the_round_does_not_accept_is_refused(self, env):
        with pytest.raises(F.Refused, match="does not accept"):
            run(env, architecture="other-v1")


class TestSignedClient:
    """The client signs exactly what it sends: the server-side verifier from the
    SDK accepts it, bound to the API's hotkey."""

    def test_signed_requests_verify_with_the_sdk(self):
        pytest.importorskip("bittensor")
        import httpx

        store = chain.nonce_store(120.0)
        miner = chain.keypair_from_secret("//Signet-Test-Miner")
        api = chain.keypair_from_secret("//Signet-Test-API")
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == P.PATH_INFO:
                return httpx.Response(200, json={"api_hotkey": api.ss58_address})
            caller = chain.verify_request(
                request.headers, request.content, method=request.method,
                path=request.url.raw_path.decode(), receiver=api.ss58_address, store=store,
            )
            seen.append((caller, request.method, request.url.path))
            return httpx.Response(201, json={"ok": True, "body": json.loads(request.content)})

        client = ApiClient("https://api.example", signer=miner,
                           transport=httpx.MockTransport(handler))
        request = P.UploadRequest(5, "tiny-v1", "ab" * 32, 10,
                                  PaymentRef(1, "0x" + "cd" * 32, 2))
        assert client.request_upload(request)["body"] == request.to_dict()
        assert seen == [(miner.ss58_address, "POST", P.PATH_UPLOADS)]

    def test_a_replayed_or_misdirected_request_is_rejected(self):
        pytest.importorskip("bittensor")
        miner = chain.keypair_from_secret("//Signet-Test-Miner")
        api = chain.keypair_from_secret("//Signet-Test-API")
        store = chain.nonce_store(120.0)
        body = b'{"round_id":1}'
        headers = chain.sign_request(miner, method="POST", path=P.PATH_UPLOADS, body=body,
                                     receiver=api.ss58_address)

        def verify(**changes):
            args = {"method": "POST", "path": P.PATH_UPLOADS, "receiver": api.ss58_address,
                    "store": store}
            args.update(changes)
            return chain.verify_request(headers, args.pop("body", body), **args)

        with pytest.raises(chain.RequestRejected) as other_body:
            verify(body=b'{"round_id":2}')
        assert other_body.value.code == "bad_signature"
        with pytest.raises(chain.RequestRejected) as other_path:
            verify(path=P.PATH_UPLOADS_COMPLETE)
        assert other_path.value.code == "bad_signature"
        with pytest.raises(chain.RequestRejected) as other_service:
            verify(receiver=miner.ss58_address)
        assert other_service.value.code == "wrong_receiver"
        assert verify() == miner.ss58_address
        with pytest.raises(chain.RequestRejected) as replay:
            verify()
        assert replay.value.code == "replayed_request"

    def test_a_pinned_api_hotkey_that_does_not_match_is_refused(self):
        import httpx

        def handler(request):
            return httpx.Response(200, json={"api_hotkey": "5Impostor"})

        client = ApiClient("https://api.example", api_hotkey="5Expected",
                           transport=httpx.MockTransport(handler))
        with pytest.raises(ApiError) as raised:
            client.info()
        assert raised.value.code == "api_hotkey_mismatch"

    def test_api_errors_carry_the_code(self):
        import httpx

        def handler(request):
            return httpx.Response(409, json={"error": "slot_used", "detail": "taken"})

        client = ApiClient("https://api.example", transport=httpx.MockTransport(handler))
        with pytest.raises(ApiError) as raised:
            client.round_current()
        assert (raised.value.status, raised.value.code) == (409, "slot_used")
