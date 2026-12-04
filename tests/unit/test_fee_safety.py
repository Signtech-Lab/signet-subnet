"""What keeps a fee honest: a burn that gives its value back is no payment, a
lost answer is never read as "nothing was paid", payment proofs come from the
Opentensor nodes, and miners check receipts against the owner's API key."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest

from signet.common import chain
from signet.submission.client import DEFAULT_API_HOTKEY, DEFAULT_API_URL, ApiClient
from signet.submission.payment import PaymentError, find_fee_burn

COLD, HOT = "5Cold", "5Hot"


def event(module, name, attributes=(), index=10):
    return {"extrinsic_idx": index,
            "event": {"module_id": module, "event_id": name, "attributes": attributes}}


# --------------------------------------------------------------- gamma


class TestGamma:
    # The events of finney block 9648787, extrinsic 10: utility.batch_all
    # around mint_gamma_with_stake(netuid=24, alpha_amount=143000000).
    MINT_GAMMA = [
        event("Balances", "Withdraw", (COLD, 31_000)),
        event("SubtensorModule", "AlphaBurned", (COLD, HOT, 143_000_000, 24)),
        event("SubtensorModule", "GammaMinted", (COLD, 24, 143_000_000, 1_100_000)),
        event("Utility", "ItemCompleted"),
        event("Utility", "BatchCompleted"),
        event("Balances", "Deposit", ("5Author", 31_000)),
        event("TransactionPayment", "TransactionFeePaid", (COLD, 31_000, 0)),
        event("System", "ExtrinsicSuccess"),
    ]
    # And of block 9648983, extrinsic 6: a plain burn_alpha.
    PLAIN_BURN = [
        event("Balances", "Withdraw", (COLD, 31_000)),
        event("SubtensorModule", "AlphaBurned", (COLD, HOT, 143_000_000, 24)),
        event("Balances", "Deposit", ("5Author", 31_000)),
        event("TransactionPayment", "TransactionFeePaid", (COLD, 31_000, 0)),
        event("System", "ExtrinsicSuccess"),
    ]

    def test_alpha_turned_into_gamma_does_not_pay(self):
        with pytest.raises(PaymentError) as caught:
            find_fee_burn(self.MINT_GAMMA, 10, netuid=24)
        assert caught.value.code == "not_a_plain_burn"
        assert "GammaMinted" in str(caught.value)

    def test_a_plain_burn_still_pays(self):
        burn = find_fee_burn(self.PLAIN_BURN, 10, netuid=24)
        assert (burn.payer_coldkey, burn.alpha_rao, burn.burns) == (COLD, 143_000_000, 1)

    def test_a_gamma_event_of_another_extrinsic_does_not_matter(self):
        events = self.PLAIN_BURN + [event("SubtensorModule", "GammaMinted", index=11)]
        assert find_fee_burn(events, 10, netuid=24).alpha_rao == 143_000_000


# --------------------------------------------------------------- sending the burn


class FakeSubtensor:
    def __init__(self, result=None, raises=None):
        self.result, self.raises, self.kwargs = result, raises, None

    def submit_call(self, call, wallet, **kwargs):
        self.kwargs = kwargs
        if self.raises:
            raise self.raises
        return self.result


def result(success, **fields):
    defaults = {"message": "", "error": None, "data": {}, "extrinsic_id": None, "block_hash": None}
    return SimpleNamespace(success=success, **{**defaults, **fields})


class TestSubmitOutcome:
    def test_a_landed_burn_gives_its_position(self):
        st = FakeSubtensor(result(True, extrinsic_id="9700002-0003", block_hash="0xABC"))
        assert chain.submit_coldkey_call(st, None, "call") == (9_700_002, "0xabc", 3)

    def test_the_era_is_set_so_a_lost_burn_has_a_known_window(self):
        st = FakeSubtensor(result(True, extrinsic_id="1-2", block_hash="0x1"))
        chain.submit_coldkey_call(st, None, "call")
        assert st.kwargs["period"] == chain.BURN_ERA_BLOCKS
        assert st.kwargs["wait_for_finalization"] is True

    def test_a_refused_burn_failed(self):
        st = FakeSubtensor(result(False, message="NotEnoughStakeToWithdraw"))
        with pytest.raises(chain.ChainCallFailed, match="NotEnoughStake"):
            chain.submit_coldkey_call(st, None, "call")

    def test_a_lost_answer_is_unknown_not_failed(self):
        st = FakeSubtensor(result(False, message="connection closed",
                                  data={"submission_outcome_unknown": True}))
        with pytest.raises(chain.ChainCallOutcomeUnknown):
            chain.submit_coldkey_call(st, None, "call")

    def test_an_exception_while_sending_is_unknown(self):
        st = FakeSubtensor(raises=ConnectionError("websocket closed"))
        with pytest.raises(chain.ChainCallOutcomeUnknown, match="websocket closed"):
            chain.submit_coldkey_call(st, None, "call")

    def test_a_landed_burn_with_an_unreadable_position_is_unknown(self):
        st = FakeSubtensor(result(True, extrinsic_id=None, block_hash="0x1"))
        with pytest.raises(chain.ChainCallOutcomeUnknown, match="could not be read"):
            chain.submit_coldkey_call(st, None, "call")


# --------------------------------------------------------------- nodes and keys


class TestNodes:
    def test_payment_proofs_use_only_opentensor_nodes(self, monkeypatch):
        bt = pytest.importorskip("bittensor")
        seen = []
        monkeypatch.setattr(bt, "Subtensor", lambda network, **kw: seen.append((network, kw)))
        chain.connect("finney", opentensor_only=True)
        chain.connect("wss://node.example:443", opentensor_only=True)
        chain.connect("finney")
        (_, pinned), (_, url), (_, default) = seen
        assert pinned == {"fallback_endpoints": ["wss://lite.chain.opentensor.ai:443"],
                          "archive_endpoints": ["wss://archive.chain.opentensor.ai:443"]}
        assert url == {"fallback_endpoints": [], "archive_endpoints": []}
        assert default == {}, "a miner's own reads keep the SDK's pools"
        nodes = [url for pools in chain.OPENTENSOR_NODES.values() for pool in pools for url in pool]
        assert all(".opentensor.ai:" in url for url in nodes)


class TestApiKey:
    def test_the_official_api_is_pinned_to_the_owners_key(self):
        with ApiClient(DEFAULT_API_URL) as api:
            assert api.api_hotkey == DEFAULT_API_HOTKEY
        with ApiClient(DEFAULT_API_URL + "/") as api:
            assert api.api_hotkey == DEFAULT_API_HOTKEY

    def test_a_key_given_wins(self):
        with ApiClient(DEFAULT_API_URL, api_hotkey="5Given") as api:
            assert api.api_hotkey == "5Given"

    def test_another_api_is_not_pinned(self):
        with ApiClient("http://localhost:8800") as api:
            assert api._api_hotkey is None


class TestWallet:
    def test_a_missing_wallet_is_a_clear_message(self, tmp_path):
        pytest.importorskip("bittensor")
        from signet.submission.cli_common import load_wallet

        args = argparse.Namespace(wallet_name="nobody", wallet_hotkey="miner",
                                  wallet_path=str(tmp_path))
        with pytest.raises(SystemExit) as caught:
            load_wallet(args)
        assert "no wallet 'nobody' with hotkey 'miner'" in str(caught.value.code)
