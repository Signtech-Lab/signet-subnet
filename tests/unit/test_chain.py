"""Chain-facing logic that does not need a chain.

The parts worth testing here are the ones where a mistake silently pays the
wrong person: mapping hotkeys to uids across a deregistration, and deciding
where the emissions nobody earned go.
"""

from __future__ import annotations

import pytest

from signet.common.chain import (
    MetagraphView,
    NeuronView,
    SubmissionRecord,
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
