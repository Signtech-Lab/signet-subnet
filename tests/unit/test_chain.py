"""Chain-facing logic that does not need a chain.

The parts worth testing here are the ones where a mistake silently pays the
wrong person: mapping hotkeys to uids across a deregistration, and deciding
where the emissions nobody earned go.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from signet.common.chain import (
    MAX_RAW_FIELD_BYTES,
    MetagraphView,
    NeuronView,
    SubmissionRecord,
    fetch_commitments,
    resolve_weight_vector,
)
from signet.common.commitments import Commitment


def metagraph(hotkeys: list[str], owner: str = "owner") -> MetagraphView:
    neurons = [
        NeuronView(uid=i, hotkey=hk, stake=1.0, is_validator=False)
        for i, hk in enumerate([owner, *hotkeys])
    ]
    return MetagraphView(
        netuid=1, block=100, owner_hotkey=owner, neurons=neurons, submissions=[]
    )


class TestWeightResolution:
    def test_maps_hotkeys_to_uids(self):
        view = metagraph(["alice", "bob"])
        uids, values = resolve_weight_vector({"alice": 0.5, "bob": 0.3}, view)
        assert dict(zip(uids, values, strict=True))[view.uid_of("alice")] == pytest.approx(0.5)

    def test_deregistered_hotkey_is_dropped_not_reassigned(self):
        # Its uid may now belong to a new registrant. Paying them for a
        # predecessor's work is worse than paying nobody.
        view = metagraph(["alice"])
        uids, values = resolve_weight_vector({"alice": 0.4, "ghost": 0.4}, view)
        assert view.uid_of("alice") in uids
        assert len([u for u in uids if u != view.owner_uid()]) == 1

    def test_shortfall_burns_to_the_owner(self):
        view = metagraph(["alice"])
        uids, values = resolve_weight_vector({"alice": 0.4}, view)
        assert sum(values) == pytest.approx(1.0)
        assert values[uids.index(view.owner_uid())] == pytest.approx(0.6)

    def test_burn_merges_when_owner_also_mined(self):
        view = metagraph(["alice"])
        uids, values = resolve_weight_vector({"alice": 0.3, "owner": 0.2}, view)
        assert uids.count(view.owner_uid()) == 1
        assert sum(values) == pytest.approx(1.0)
        assert values[uids.index(view.owner_uid())] == pytest.approx(0.7)

    def test_full_round_burns_nothing(self):
        view = metagraph([f"m{i}" for i in range(10)])
        weights = {f"m{i}": 0.1 for i in range(10)}
        uids, values = resolve_weight_vector(weights, view)
        assert sum(values) == pytest.approx(1.0)
        assert view.owner_uid() not in uids

    def test_zero_weights_are_omitted(self):
        view = metagraph(["alice", "bob"])
        uids, _ = resolve_weight_vector({"alice": 0.5, "bob": 0.0}, view)
        assert view.uid_of("bob") not in uids

    def test_missing_owner_abstains_rather_than_renormalise(self):
        # A short vector would be renormalised by the chain across the paid
        # miners, which is the redistribution the emission design forbids, and
        # inventing a burn target would hand the remainder to an arbitrary
        # neuron. With nowhere to burn, no weights are set.
        view = metagraph(["alice"], owner="not-registered")
        view.neurons = [n for n in view.neurons if n.hotkey != "not-registered"]
        uids, values = resolve_weight_vector({"alice": 0.4}, view)
        assert uids == [] and values == []

    def test_no_shortfall_needs_no_owner(self):
        view = metagraph(["alice"], owner="not-registered")
        view.neurons = [n for n in view.neurons if n.hotkey != "not-registered"]
        uids, values = resolve_weight_vector({"alice": 1.0}, view)
        assert len(uids) == 1 and sum(values) == pytest.approx(1.0)


class TestSubmissionBinding:
    def test_record_carries_the_committing_hotkey(self):
        # The validator refuses a manifest whose declared hotkey differs from
        # the one that committed it, so the two must travel together.
        record = SubmissionRecord(
            hotkey="alice",
            uid=3,
            block=99,
            commitment=Commitment(digest="a" * 64, uri="hf:alice/m/manifest.json"),
        )
        assert record.hotkey == "alice"
        assert record.commitment.digest == "a" * 64


class TestModelReference:
    """The submission is a model repository, and its loader is part of it."""

    def _ref(self, **changes):
        from signet.common import constants as C
        from signet.common.schemas import ModelRef

        obj = {
            "provider": "r2",
            "repo": "5FteamHotkey/signet-model",
            "revision": "v1",
            "files_sha256": {"model.safetensors": "cd" * 32, "signet_model.py": "ef" * 32},
            "entry": "signet_model:Model",
            "runtime": C.DEFAULT_RUNTIME,
        }
        obj.update(changes)
        return ModelRef.parse(obj)

    def test_entry_and_runtime_default(self):
        from signet.common import constants as C

        ref = self._ref()
        assert ref.entry == C.MODEL_ENTRY_DEFAULT
        assert ref.runtime in C.RUNTIME_PROFILES

    def test_entry_module_must_be_hashed(self):
        from signet.common.schemas import SchemaError

        with pytest.raises(SchemaError):
            self._ref(files_sha256={"model.safetensors": "cd" * 32})

    def test_runtime_must_be_offered_by_the_network(self):
        from signet.common.schemas import SchemaError

        with pytest.raises(SchemaError):
            self._ref(runtime="whatever-i-built")


class TestCommitmentPath:
    """The document that goes on chain must survive a round trip.

    Manifest.parse is exercised everywhere; to_dict was not, and a schema
    change that missed it broke every miner's commit and every validator's
    round while the whole suite stayed green.
    """

    def _manifest(self, **changes):
        from signet.common import constants as C
        from signet.common.schemas import Manifest

        model = {
            "provider": "r2",
            "repo": "5FteamHotkey/signet-model",
            "revision": "v1",
            "files_sha256": {"model.safetensors": "cd" * 32, "signet_model.py": "ef" * 32},
            "entry": "signet_model:Model",
            "runtime": C.DEFAULT_RUNTIME,
        }
        model.update(changes)
        return Manifest.parse({
            "schema_version": C.MANIFEST_SCHEMA_VERSION,
            "hotkey": "5F" + "x" * 46,
            "model": model,
            "declaration": {
                "total_parameters": 610_000_000, "trainable_parameters": 0,
                "architecture_family": "pose-encoder+mt5",
                "base_model_provenance": "google/mt5-base", "precision": "bf16",
            },
            "declared_seed": 42,
        })

    def test_to_dict_round_trips_through_parse(self):
        import json

        from signet.common.hashing import manifest_digest
        from signet.common.schemas import Manifest

        m = self._manifest()
        again = Manifest.parse(json.loads(json.dumps(m.to_dict())))
        assert manifest_digest(m) == manifest_digest(again)

    def test_entry_and_runtime_are_committed(self):
        # Both decide what code runs. Left out of the digest, either could be
        # swapped after the round froze without invalidating the commitment.
        from signet.common.hashing import manifest_digest

        base = manifest_digest(self._manifest())
        swapped_entry = self._manifest(
            entry="other_module:Model",
            files_sha256={"model.safetensors": "cd" * 32, "signet_model.py": "ef" * 32,
                          "other_module.py": "ab" * 32},
        )
        assert manifest_digest(swapped_entry) != base
        assert base != manifest_digest(
            self._manifest(files_sha256={"model.safetensors": "11" * 32,
                                         "signet_model.py": "ef" * 32})
        )

    def test_an_unoffered_runtime_never_reaches_the_digest(self):
        from signet.common.schemas import SchemaError

        with pytest.raises(SchemaError):
            self._manifest(runtime="something-we-do-not-run")

    def test_preflight_passes_a_valid_submission(self):
        from signet.miner.submit import preflight

        assert preflight(self._manifest()) == []

    def test_declared_paths_stay_inside_the_artifact(self):
        from signet.common.schemas import SchemaError

        for bad in ("../escape.bin", "/etc/passwd"):
            with pytest.raises(SchemaError):
                self._manifest(files_sha256={"signet_model.py": "ef" * 32, bad: "cd" * 32})


class FakeGraph:
    """The shape `subtensor.subnets.metagraph()` really returns.

    Checked against finney netuid 3, which uses commitments: `commitments` is
    keyed by **uid as an int**, and each `NeuronCommitment` carries `uid`,
    `hotkey`, `block`, `data` (already decoded to `str`), `encrypted` and
    `revealed`. The hotkey on the record is the account that signed the write,
    which is why the readers attribute to it rather than to the neuron holding
    that uid now.
    """

    def __init__(self, neurons: dict[int, str], commitments: dict[int, str],
                 *, unrevealed: set[int] = frozenset()):
        self.block = 100
        self.owner_hotkey = "owner"
        self.neurons = [
            SimpleNamespace(uid=uid, hotkey=hk, total_stake=1.0, validator_permit=False)
            for uid, hk in neurons.items()
        ]
        self.commitments = {
            uid: SimpleNamespace(
                uid=uid, hotkey=neurons.get(uid, f"unregistered-{uid}"),
                data=data, block=90,
                encrypted=uid in unrevealed, revealed=[],
            )
            for uid, data in commitments.items()
        }


class FakeSubtensor:
    def __init__(self, graph: FakeGraph):
        self.subnets = SimpleNamespace(metagraph=lambda netuid: graph)


class TestRawCommitments:
    """`fetch_commitments` is what the grant service reads. It must not filter,
    because a grant request occupies the same commitment slot as a manifest under
    a different magic string."""

    def graph(self) -> FakeGraph:
        return FakeGraph(
            neurons={0: "owner", 1: "alice", 2: "bob", 3: "carol"},
            commitments={
                1: "signet-grant/1|" + "A" * 43,
                2: "signet/2|deadbeef|https://example.invalid/m.json",
                3: "somebody-elses-subnet/7|whatever",
            },
        )

    def test_a_grant_request_is_returned_not_filtered_out(self):
        payloads, _ = fetch_commitments(FakeSubtensor(self.graph()), netuid=1)
        assert payloads["alice"].startswith("signet-grant/1|")

    def test_manifests_and_foreign_payloads_come_back_for_the_caller_to_reject(self):
        payloads, _ = fetch_commitments(FakeSubtensor(self.graph()), netuid=1)
        assert set(payloads) == {"alice", "bob", "carol"}

    def test_a_hotkey_with_no_commitment_is_absent_not_empty(self):
        payloads, _ = fetch_commitments(FakeSubtensor(self.graph()), netuid=1)
        assert "owner" not in payloads

    def test_the_registered_set_is_every_neuron_not_only_the_committers(self):
        """It comes from the same read as the payloads on purpose: a second call
        could see a hotkey that deregistered in between and mint for a slot
        nobody is accountable for."""
        _, registered = fetch_commitments(FakeSubtensor(self.graph()), netuid=1)
        assert registered == {"owner", "alice", "bob", "carol"}

    def test_a_payload_is_attributed_to_the_signer_not_to_the_uids_current_holder(self):
        """A uid recycled between the neuron read and the commitment read would
        otherwise credit whoever holds the slot now. The record names who signed."""
        graph = FakeGraph(neurons={1: "alice"}, commitments={1: "x"})
        graph.commitments[1].hotkey = "bob-who-actually-committed"
        payloads, _ = fetch_commitments(FakeSubtensor(graph), netuid=1)
        assert payloads == {"bob-who-actually-committed": "x"}

    def test_an_unrevealed_commit_reveal_payload_is_not_parsed_as_a_request(self):
        """Commit-reveal timelock-encrypts the payload until the chain reveals it
        at its drand round. There is nothing to read yet."""
        graph = FakeGraph(neurons={1: "alice"}, commitments={1: "ciphertext"},
                          unrevealed={1})
        payloads, registered = fetch_commitments(FakeSubtensor(graph), netuid=1)
        assert payloads == {}
        assert registered == {"alice"}

    def test_a_commitment_with_no_hotkey_on_it_is_dropped(self):
        graph = FakeGraph(neurons={1: "alice"}, commitments={1: "x"})
        graph.commitments[1].hotkey = ""
        payloads, _ = fetch_commitments(FakeSubtensor(graph), netuid=1)
        assert payloads == {}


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
        """Both readers take the whole round from one call, which only works
        while the commitments really do come back inline with the neurons. If a
        later SDK moves them behind a per-uid read, this says so here instead of
        as an empty round on a live validator."""
        namespaces = pytest.importorskip("bittensor.namespaces")
        for field in ("block", "owner_hotkey", "neurons", "commitments"):
            assert field in namespaces.Metagraph.__annotations__, (
                f"fetch_metagraph reads metagraph.{field}, absent from this SDK"
            )
        for field in ("uid", "hotkey", "total_stake", "validator_permit"):
            assert field in namespaces.Neuron.__annotations__
        for field in ("data", "block"):
            assert field in namespaces.NeuronCommitment.__annotations__, (
                f"the commitment readers use record.{field}, absent from this SDK"
            )

    def test_the_call_signature_the_module_composes_against(self):
        """`CommitmentInfo` is `Any` in the generated calls, so the payload shape
        is checked by the codec at compose time and nothing here can catch a
        mistake in it. Verified once against finney's own metadata: the composed
        call is pallet 18, call 0, and the payload lands in a `Raw<len>` variant
        of the `Data` enum. Raw128 composes and Raw129 does not, which is where
        MAX_RAW_FIELD_BYTES comes from: it is the codec's ceiling, not a
        self-imposed budget.
        """
        calls = pytest.importorskip("bittensor._generated").calls
        signature = inspect.signature(calls.Commitments.set_commitment)
        assert list(signature.parameters) == ["netuid", "info"], (
            "write_raw_commitment composes set_commitment(netuid=, info=)"
        )
        assert MAX_RAW_FIELD_BYTES == 128, (
            "the Data enum stops at Raw128; a larger payload cannot be encoded at all"
        )

    def test_the_submit_path_takes_the_hotkey_signer(self):
        """A commitment is a statement by the neuron. `submit_call` defaults to
        the coldkey, so the signer has to be named, and the name has to be real."""
        bt = pytest.importorskip("bittensor")
        executor = pytest.importorskip("bittensor.executor")
        parameters = inspect.signature(executor.Executor.submit_call).parameters
        assert "signer" in parameters
        assert parameters["signer"].default == "coldkey", (
            "the default is what makes naming signer='hotkey' necessary"
        )
        assert hasattr(bt.Subtensor, "submit_call")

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

    def test_the_metagraph_read_includes_commitments_by_default(self):
        """Both readers take the whole round from one call. If commitments stopped
        being inline, a round would silently see no submissions at all."""
        namespaces = pytest.importorskip("bittensor.namespaces")
        parameters = inspect.signature(namespaces.NAMESPACES["subnets"].metagraph).parameters
        assert "commitments" in parameters
        assert parameters["commitments"].default is True

    def test_the_commitments_call_the_module_composes_exists(self):
        """There is no `set_commitment` intent, so the call is composed by hand
        from the generated metadata. That is exactly the kind of thing that goes
        stale silently across an SDK bump."""
        calls = pytest.importorskip("bittensor._generated").calls
        assert hasattr(calls, "Commitments")
        assert hasattr(calls.Commitments, "set_commitment")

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
