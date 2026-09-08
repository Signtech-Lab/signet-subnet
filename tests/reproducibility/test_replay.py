"""Replay determinism.

The subnet's dispute mechanism is re-execution: any round can be re-run months
later and must produce identical numbers. That holds only if every source of
variation in the pipeline is seeded from the round, so these tests pin the
places where non-determinism would otherwise creep in unnoticed.
"""

from __future__ import annotations

from datetime import date

import pytest

from signet.common import constants as C
from signet.common.hashing import canonical_json, manifest_digest
from signet.holdout.corpus import Clip, Corpus
from signet.scoring.bootstrap import paired_bootstrap_p_value, resolve_leader
from signet.scoring.grounding import deranged_references, derangement_seed


def build_corpus(n_sources: int = 40, per_source: int = 12) -> Corpus:
    clips = []
    for slice_name in C.SLICE_SIZES:
        for s in range(n_sources):
            for i in range(per_source):
                clips.append(
                    Clip(
                        clip_id=f"{slice_name}_{s:03d}_{i:02d}",
                        slice_name=slice_name,
                        source_id=f"{slice_name}_src_{s:03d}",
                        duration_seconds=7.0,
                        signer_id=f"signer_{s % 12:02d}",
                        reference=f"reference sentence {slice_name} {s} {i}",
                    )
                )
    return Corpus(clips)


class TestCorpusDraw:
    def test_same_round_draws_same_clips(self):
        today = date(2026, 8, 6)
        a = build_corpus().draw(round_id=1234, today=today)
        b = build_corpus().draw(round_id=1234, today=today)
        assert a.clip_ids("studio") == b.clip_ids("studio")
        assert a.clip_ids("canary") == b.clip_ids("canary")

    def test_different_rounds_draw_differently(self):
        today = date(2026, 8, 6)
        a = build_corpus().draw(round_id=1, today=today)
        b = build_corpus().draw(round_id=2, today=today)
        assert a.clip_ids("studio") != b.clip_ids("studio")

    def test_slice_sizes_are_exact(self):
        draw = build_corpus().draw(round_id=7, today=date(2026, 8, 6))
        for name, size in C.SLICE_SIZES.items():
            assert len(draw.clips[name]) == size

    def test_cooldown_excludes_recent_clips(self):
        corpus = build_corpus()
        today = date(2026, 8, 6)
        first = corpus.draw(round_id=1, today=today)
        drawn = set(first.clip_ids("canary"))

        # Next day: everything just drawn is inside the cooldown window.
        second = corpus.draw(round_id=2, today=date(2026, 8, 7))
        assert not drawn & set(second.clip_ids("canary"))

    def test_no_single_source_dominates_a_slice(self):
        # The grounding ratio is meaningless on clips from one recording:
        # deranged references match nearly as well as true ones. This cap is
        # what keeps the subnet's central anti-fraud measurement working.
        draw = build_corpus().draw(round_id=99, today=date(2026, 8, 6))
        for name, clips in draw.clips.items():
            counts: dict[str, int] = {}
            for clip in clips:
                counts[clip.source_id] = counts.get(clip.source_id, 0) + 1
            cap = max(1, int(C.SLICE_SIZES[name] * Corpus.MAX_SOURCE_FRACTION))
            assert max(counts.values()) <= cap


class TestDerangementReplay:
    def test_seed_is_a_pure_function_of_round_and_slice(self):
        assert derangement_seed(42, "canary") == derangement_seed(42, "canary")
        assert derangement_seed(42, "canary") != derangement_seed(43, "canary")
        assert derangement_seed(42, "canary") != derangement_seed(42, "studio")

    def test_deranged_references_replay_identically(self):
        refs = [f"sentence {i}" for i in range(300)]
        assert deranged_references(refs, 5, "studio") == deranged_references(refs, 5, "studio")

    def test_no_reference_pairs_with_itself(self):
        refs = [f"sentence {i}" for i in range(300)]
        deranged = deranged_references(refs, 5, "studio")
        assert all(a != b for a, b in zip(refs, deranged, strict=True))


class TestCanonicalSerialisation:
    def test_digest_is_key_order_independent(self):
        a = {"b": 2, "a": 1, "c": {"y": 2, "x": 1}}
        b = {"a": 1, "c": {"x": 1, "y": 2}, "b": 2}
        assert canonical_json(a) == canonical_json(b)
        assert manifest_digest(a) == manifest_digest(b)

    def test_digest_is_stable_across_processes(self):
        # Hard-coded rather than compared to a fresh computation: this catches a
        # serialisation change that would silently invalidate every commitment
        # already on chain.
        assert manifest_digest({"a": 1}) == (
            "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"
        )


class TestBootstrapReplay:
    def test_p_value_is_deterministic(self):
        challenger = [0.5 + i * 0.001 for i in range(300)]
        incumbent = [0.5 for _ in range(300)]
        assert paired_bootstrap_p_value(challenger, incumbent, seed=0) == (
            paired_bootstrap_p_value(challenger, incumbent, seed=0)
        )

    def test_no_advantage_is_not_significant(self):
        flat = [0.5] * 300
        assert paired_bootstrap_p_value(flat, flat, seed=0) == 1.0

    def test_clear_advantage_is_significant(self):
        challenger = [0.8] * 300
        incumbent = [0.5] * 300
        assert paired_bootstrap_p_value(challenger, incumbent, seed=0) < C.BOOTSTRAP_ALPHA

    def test_marginal_advantage_does_not_move_the_leader(self):
        # One or two points of metric difference over 300 clips is noise. Without
        # the significance requirement the leaderboard reorders every round and
        # emissions look arbitrary.
        import random

        # The per-clip *difference* must carry realistic noise. A uniform shift
        # applied to every clip has zero paired variance and is genuinely
        # significant however small it is — which is correct behaviour, not the
        # case this test is about.
        rng = random.Random(0)
        incumbent = [rng.gauss(0.5, 0.2) for _ in range(300)]
        challenger = [v + rng.gauss(0.002, 0.15) for v in incumbent]
        leader = resolve_leader(
            ["challenger", "incumbent"],
            {"challenger": challenger, "incumbent": incumbent},
            previous_leader="incumbent",
        )
        assert leader == "incumbent"

    def test_absent_leader_cannot_defend(self):
        leader = resolve_leader(["newcomer"], {"newcomer": [0.5] * 10}, previous_leader="gone")
        assert leader == "newcomer"


class TestPipelineOrdering:
    def test_scoring_does_not_depend_on_submission_order(self):
        from signet.scoring.emissions import compute_emissions
        from tests.unit.test_scoring import make_score

        a, b, c = make_score("a", 0.6, 0.5), make_score("b", 0.5, 0.4), make_score("c", 0.4, 0.3)
        forward = compute_emissions([a, b, c])
        reverse = compute_emissions([c, b, a])
        assert forward == pytest.approx(reverse)
