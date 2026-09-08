"""Attacks a submission can attempt, and what stops each one.

Each test names a way a miner could earn emissions without producing a better
sign-language translation model, and asserts the specific mechanism that
prevents it. A failure here is not a broken test — it is an open exploit.
"""

from __future__ import annotations

import pytest

from signet.common import constants as C
from signet.common.schemas import Manifest, SchemaError, SliceScores, SubmissionScore
from signet.pose.layout import PoseLayoutError, validate_pose
from signet.scoring import gates
from signet.scoring.aggregate import composite
from signet.scoring.emissions import compute_emissions

VALID_MANIFEST = {
    "schema_version": C.MANIFEST_SCHEMA_VERSION,
    "hotkey": "5F" + "x" * 46,
    "model": {
        "provider": "r2",
        "repo": "5FaliceHotkey/signet-model",
        "revision": "v1",
        "files_sha256": {"model.safetensors": "9c" * 32, "signet_model.py": "7d" * 32},
        "entry": "signet_model:Model",
        "runtime": C.DEFAULT_RUNTIME,
    },
    "declaration": {
        "total_parameters": 610_000_000,
        "trainable_parameters": 610_000_000,
        "architecture_family": "pose-encoder+mt5",
        "base_model_provenance": "google/mt5-base",
        "precision": "bf16",
    },
    "declared_seed": 42,
}


def replace(section: str, **changes) -> dict:
    manifest = {k: (dict(v) if isinstance(v, dict) else v) for k, v in VALID_MANIFEST.items()}
    manifest[section] = {**manifest[section], **changes}
    return manifest


class TestSwapAfterScoring:
    """Publish one artifact, be scored on it, then serve another."""

    def test_traversal_in_the_revision_rejected(self):
        # The revision is joined onto a URL and a cache path; escaping either
        # would read bytes the commitment never pinned.
        with pytest.raises(SchemaError) as exc:
            Manifest.parse(replace("model", revision="../other"))
        assert exc.value.code == "R02"

    def test_undeclared_entry_module_rejected(self):
        # The loader is code the validator imports. Left out of files_sha256 it
        # would be unhashed, and could be rewritten after the round froze.
        with pytest.raises(SchemaError) as exc:
            Manifest.parse(replace("model", files_sha256={"model.safetensors": "9c" * 32}))
        assert exc.value.code == "R03"

    def test_unoffered_runtime_rejected(self):
        # The environment is the network's. A submission cannot name its own.
        with pytest.raises(SchemaError) as exc:
            Manifest.parse(replace("model", runtime="cuda13-torch3"))
        assert exc.value.code == "R03"

    def test_tampered_weights_fail_hash_gate(self):
        verdict = gates.gate_weight_hashes(False, ["model.safetensors: sha256 aa != declared bb"])
        assert not verdict.passed
        assert verdict.code == "R01"


class TestOversizedModel:
    """Win by scale rather than by better representation."""

    def test_a_large_declaration_is_no_longer_refused(self):
        # There is no parameter ceiling any more: every miner starts from the
        # same published base, so a declaration of any size parses. What bounds a
        # submission is fitting the VRAM budget, which is checked by running it.
        big = Manifest.parse(replace("declaration", total_parameters=70_000_000_000))
        assert big.declaration.total_parameters == 70_000_000_000

    def test_counted_total_is_what_binds(self):
        # Declaring a small adapter while loading a large frozen base. Size is no
        # longer capped, but the declaration still has to be honest: what the
        # validator counted by traversal is what the record shows.
        assert not gates.gate_parameter_declaration(
            counted=7_000_000_000, declared=20_000_000
        ).passed

    def test_small_drift_tolerated(self):
        # A miner counting slightly differently is not a misdeclaration.
        assert gates.gate_parameter_declaration(counted=1_000_000, declared=1_005_000).passed


class TestLanguagePriorBluffing:
    """Emit fluent in-register English without reading the video."""

    def _score(self, canary_chrf: float, canary_chrf_deranged: float) -> SubmissionScore:
        score = SubmissionScore(hotkey="bluffer")
        for name, n in C.SLICE_SIZES.items():
            if name == C.CANARY_SLICE:
                score.slices[name] = SliceScores(
                    name, n, 8.0, canary_chrf, 0.5, 0.4, canary_chrf_deranged, 0.05
                )
            else:
                score.slices[name] = SliceScores(name, n, 12.0, 30.0, 0.55, 0.5, 3.0, 0.05)
        score.pose_error = 0.1
        return composite(score)

    def test_high_in_domain_score_does_not_rescue_a_bluffer(self):
        # The point of the gate: excellent main-slice metrics, canary grounding
        # ratio at the floor, and the composite is still zero.
        score = self._score(canary_chrf=6.0, canary_chrf_deranged=5.0)
        assert score.rejected and score.rejection_code == "R14"
        assert score.s_total == 0.0
        assert score.s_translation > 0.0  # it did score well in-domain

    def test_rejected_bluffer_earns_no_emissions(self):
        weights = compute_emissions([self._score(6.0, 5.0)])
        assert sum(weights.values()) == 0.0


class TestPoseFabrication:
    """Satisfy the pose requirement without producing usable pose."""

    def test_wrong_landmark_count_rejected(self):
        with pytest.raises(PoseLayoutError):
            validate_pose([[[0.0, 0.0, 0.0, 1.0]] * 133])  # RTMPose layout

    def test_iris_inflated_face_rejected(self):
        # 478 face landmarks instead of the canonical 468 — the exact mistake a
        # miner makes by passing MediaPipe's raw output straight through.
        with pytest.raises(PoseLayoutError):
            validate_pose([[[0.0, 0.0, 0.0, 1.0]] * 553])

    def test_ragged_frames_rejected(self):
        frames = [[[0.0, 0.0, 0.0, 1.0]] * C.N_LANDMARKS for _ in range(3)]
        frames[1] = frames[1][:-1]
        with pytest.raises(PoseLayoutError):
            validate_pose(frames)

    def test_empty_pose_rejected(self):
        with pytest.raises(PoseLayoutError):
            validate_pose([])


class TestClipSelection:
    """Raise an average by declining the clips you find hard."""

    def test_missing_lines_rejected(self):
        assert not gates.gate_clip_coverage(n_in=300, n_out=287).passed

    def test_duplicate_lines_rejected(self):
        assert not gates.gate_clip_coverage(n_in=300, n_out=301).passed


class TestProxyingAndNondeterminism:
    def test_egress_attempt_rejected_even_though_blocked(self):
        # Networking is already off, so the attempt could not have succeeded.
        # It is still a rejection: the code path exists, so the artifact is not
        # self-contained and cannot be re-run by anyone else.
        assert not gates.gate_no_egress(attempted=True).passed

    def test_nondeterminism_rejected(self):
        assert not gates.gate_determinism(False, "differing output").passed

    def test_wallclock_overrun_rejected(self):
        assert not gates.gate_wallclock(compute_seconds=5000.0, video_seconds=100.0).passed
        assert gates.gate_wallclock(compute_seconds=100.0, video_seconds=100.0).passed


class TestInfrastructureIsNotBlamedOnMiners:
    def test_container_crash_is_infrastructure(self):
        # A host that ran out of disk has not shown the submission to fail
        # anything. Rounds retry rather than publishing a rejection.
        verdict = gates.gate_container_ran(False, "no space left on device")
        assert gates.is_infrastructure_failure(verdict)

    def test_submission_failures_are_not_infrastructure(self):
        assert not gates.is_infrastructure_failure(gates.gate_determinism(False))
        assert not gates.is_infrastructure_failure(
            gates.gate_parameter_declaration(counted=7_000_000_000, declared=20_000_000)
        )
        # A model too large for the VRAM budget fails to load. That is the
        # submission's constraint to meet, not the validator's to absorb — if it
        # abstained instead, one oversized submission would stall every round.
        assert not gates.is_infrastructure_failure(gates.gate_model_loaded(False, "CUDA OOM"))


class TestOneModelOneRank:
    """Submitting the same model under several hotkeys.

    The arena pays `exp(-0.45 x rank)`, so ranks 1-3 are worth about 75% of the
    pool against 37% for rank 1 alone. A miner with three registrations and one
    model would collect roughly twice what they earned, funded by everyone who
    submitted something different. Weights are public here, so a stranger can
    run the same play against a leading model they simply downloaded.
    """

    def test_identical_output_under_three_hotkeys_earns_one_rank(self):
        from signet.scoring.duplicates import find_duplicates

        rows = [
            ("mallory1", "digest-A", "files-A", 100),
            ("mallory2", "digest-A", "files-A", 101),
            ("mallory3", "digest-A", "files-A", 102),
            ("bob", "digest-B", "files-B", 103),
        ]
        duplicates = find_duplicates(rows)
        assert set(duplicates) == {"mallory2", "mallory3"}
        assert all(d.original == "mallory1" for d in duplicates.values())
        assert "bob" not in duplicates

    def test_the_earliest_commitment_survives_not_the_best_hotkey(self):
        """Copying a published model must earn nothing, and being copied must
        cost the original nothing — so order decides, not identity."""
        from signet.scoring.duplicates import find_duplicates

        # The copier committed later despite a lexicographically smaller hotkey.
        rows = [("aaa_copier", "d", "f", 900), ("zzz_original", "d", "f", 100)]
        duplicates = find_duplicates(rows)
        assert set(duplicates) == {"aaa_copier"}
        assert duplicates["aaa_copier"].original == "zzz_original"

    def test_padding_a_weight_file_does_not_evade_the_check(self):
        """Flipping one byte changes every file hash and nothing else. The
        comparison is behavioural for exactly this reason."""
        from signet.scoring.duplicates import find_duplicates

        rows = [
            ("original", "same-output", "files-A", 10),
            ("repadded", "same-output", "files-B-different", 20),
        ]
        duplicates = find_duplicates(rows)
        assert set(duplicates) == {"repadded"}
        assert duplicates["repadded"].exact_files is False
        assert "identical output" in duplicates["repadded"].detail

    def test_an_exact_repository_copy_is_reported_as_one(self):
        from signet.scoring.duplicates import find_duplicates

        rows = [("original", "d", "same-files", 10), ("cloner", "d", "same-files", 20)]
        assert find_duplicates(rows)["cloner"].exact_files is True
        assert "identical repository" in find_duplicates(rows)["cloner"].detail

    def test_different_models_are_never_collapsed(self):
        from signet.scoring.duplicates import find_duplicates

        rows = [("a", "d1", "f1", 1), ("b", "d2", "f2", 2), ("c", "d3", "f3", 3)]
        assert find_duplicates(rows) == {}

    def test_a_same_block_tie_resolves_identically_everywhere(self):
        """Two commitments in one block must not make validators disagree about
        who was rejected, which would split consensus."""
        from signet.scoring.duplicates import find_duplicates

        rows = [("bravo", "d", "f", 50), ("alpha", "d", "f", 50)]
        first = find_duplicates(rows)
        second = find_duplicates(list(reversed(rows)))
        assert set(first) == set(second) == {"bravo"}

    def test_the_collapse_removes_the_extra_arena_take(self):
        """The whole point, measured in emissions rather than in ranks."""
        from signet.scoring.emissions import compute_emissions

        class S:
            def __init__(s, h, t, rejected=False):
                s.hotkey, s.s_total, s.rejected = h, t, rejected

        unmitigated = compute_emissions(
            [S("m1", 0.5), S("m2", 0.5), S("m3", 0.5), S("bob", 0.45)]
        )
        captured = sum(v for k, v in unmitigated.items() if k.startswith("m"))

        collapsed = compute_emissions(
            [S("m1", 0.5), S("m2", 0.0, True), S("m3", 0.0, True), S("bob", 0.45)]
        )
        after = sum(v for k, v in collapsed.items() if k.startswith("m"))

        assert captured > 0.7, captured
        assert after < 0.5, after
        assert collapsed["bob"] > unmitigated["bob"]
