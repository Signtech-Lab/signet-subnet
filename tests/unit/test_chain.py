"""Chain-facing logic that does not need a chain.

What is worth testing without one: that the metagraph is read into the shape
the validator's weight setting relies on (the owner's UID found from the
owner's hotkey, never assumed), and that the SDK names this module calls exist
on the installed SDK.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from signet.common.chain import MetagraphView, NeuronView, fetch_metagraph


def metagraph(hotkeys: list[str], owner: str = "owner") -> MetagraphView:
    neurons = [NeuronView(uid=i, hotkey=hk) for i, hk in enumerate([owner, *hotkeys])]
    return MetagraphView(netuid=1, block=100, owner_hotkey=owner, neurons=neurons)


class TestMetagraphView:
    def test_uids_come_from_hotkeys(self):
        view = metagraph(["alice", "bob"])
        assert view.uid_of("bob") == 2
        assert view.uid_of("carol") is None
        assert view.hotkeys() == ["owner", "alice", "bob"]

    def test_the_owner_uid_is_wherever_the_owner_hotkey_is(self):
        view = MetagraphView(netuid=1, block=1, owner_hotkey="owner",
                             neurons=[NeuronView(0, "squatter"), NeuronView(5, "owner")])
        assert view.owner_uid() == 5

    def test_no_owner_uid_when_the_owner_is_not_registered(self):
        view = MetagraphView(netuid=1, block=1, owner_hotkey="owner",
                             neurons=[NeuronView(0, "squatter")])
        assert view.owner_uid() is None


class TestFetchMetagraph:
    def subtensor(self, neurons, owner="owner", block=1234):
        graph = SimpleNamespace(block=block, owner_hotkey=owner, neurons=neurons)
        subnets = SimpleNamespace(metagraph=lambda netuid: graph)
        return SimpleNamespace(subnets=subnets)

    def test_reads_uids_hotkeys_permits_and_owner(self):
        neurons = [SimpleNamespace(uid=0, hotkey="owner", validator_permit=True),
                   SimpleNamespace(uid=1, hotkey="alice", validator_permit=False)]
        view = fetch_metagraph(self.subtensor(neurons), 7)
        assert (view.netuid, view.block, view.owner_hotkey) == (7, 1234, "owner")
        assert view.neurons == [NeuronView(0, "owner", True), NeuronView(1, "alice", False)]
        assert view.owner_uid() == 0

    def test_a_missing_owner_reads_as_none_not_as_uid_zero(self):
        neurons = [SimpleNamespace(uid=0, hotkey="someone", validator_permit=False)]
        view = fetch_metagraph(self.subtensor(neurons, owner=None), 7)
        assert view.owner_hotkey == ""
        assert view.owner_uid() is None


class TestTheSDKSurfaceIsRealAndLivesInOnePlace:
    """Two defects of the same shape got as far as a release: the grant service
    and the grant request script were both written against the v8 SDK
    (`bt.subtensor(...)`, `subtensor.metagraph(...)`, `subtensor.get_commitment(...)`,
    `subtensor.commit(...)`), none of which exists on the v11 `Subtensor` the
    subnet pins. Neither could ever have run, and the unit tests did not notice
    because both were covered only through in-memory doubles.

    A double proves the policy is right. It cannot prove the SDK call is real.
    These two checks close that gap from both sides: the names have to exist on
    the installed SDK, and no second module is allowed to invent its own.
    """

    #: Every attribute path `signet.common.chain` reaches for. Written out rather
    #: than discovered so that dropping a call from the module fails this list
    #: too, instead of quietly shrinking what is checked.
    USED = [
        ("bittensor", "Subtensor"),
        ("bittensor", "Wallet"),
        ("bittensor", "SetWeights"),
    ]

    def test_every_sdk_name_the_module_uses_exists_on_the_installed_sdk(self):
        bt = pytest.importorskip("bittensor")
        missing = [f"{mod}.{name}" for mod, name in self.USED if not hasattr(bt, name)]
        assert not missing, f"signet.common.chain calls {missing}, absent from this SDK"

    def test_the_subtensor_methods_the_module_calls_exist(self):
        bt = pytest.importorskip("bittensor")
        for name in ("submit_call", "execute"):
            assert hasattr(bt.Subtensor, name), (
                f"signet.common.chain calls Subtensor.{name}(), absent from this SDK"
            )

    def test_the_subnets_namespace_and_its_metagraph_read_exist(self):
        """`subtensor.subnets` is bound per instance, so it is checked through
        the namespace registry rather than on the class."""
        namespaces = pytest.importorskip("bittensor.namespaces")
        assert "subnets" in namespaces.NAMESPACES
        assert hasattr(namespaces.NAMESPACES["subnets"], "metagraph")

    def test_the_metagraph_carries_the_fields_the_module_reads_off_it(self):
        namespaces = pytest.importorskip("bittensor.namespaces")
        for field in ("block", "owner_hotkey", "neurons"):
            assert field in namespaces.Metagraph.__annotations__, (
                f"fetch_metagraph reads metagraph.{field}, absent from this SDK"
            )
        for field in ("uid", "hotkey", "validator_permit"):
            assert field in namespaces.Neuron.__annotations__

    def test_the_result_fields_the_module_reads_are_real(self):
        """`success`, `message` and `error` are read off every write result."""
        executor = pytest.importorskip("bittensor.executor")
        fields = executor.ExtrinsicResult.__dataclass_fields__
        for name in ("success", "message", "error"):
            assert name in fields, f"chain.py reads result.{name}"

    def test_the_weights_intent_takes_what_the_module_passes(self):
        bt = pytest.importorskip("bittensor")
        parameters = inspect.signature(bt.SetWeights.__init__).parameters
        for name in ("netuid", "uids", "weights", "version_key"):
            assert name in parameters, f"submit_weights passes SetWeights({name}=...)"

    def test_nothing_outside_this_module_talks_to_the_sdk(self):
        """One module knows the SDK's shape. A second copy of that knowledge is a
        second thing to get wrong, and it gets wrong quietly, because the code
        that has it is the code no unit test can run."""
        root = Path(__file__).resolve().parents[2]
        allowed = {root / "signet" / "common" / "chain.py"}
        offenders = []
        for path in sorted(
            [*(root / "signet").rglob("*.py"),
             *(root / "neurons").rglob("*.py"),
             *(root / "scripts").rglob("*.py")]
        ):
            if path in allowed:
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("#", 1)[0]
                if re.search(r"^\s*(import bittensor|from bittensor)", code):
                    offenders.append(f"{path.relative_to(root)}:{number}")
        assert not offenders, (
            "these import the SDK directly instead of going through "
            f"signet.common.chain: {offenders}"
        )
