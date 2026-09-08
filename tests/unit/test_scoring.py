"""Scoring behaviour.

These tests encode the decisions the scoring specification actually makes, not
the arithmetic. The arithmetic is trivial; what is worth protecting is that a
bluffer is zeroed, a register-mismatched model is not, and neither outcome can
be produced by accident after someone "simplifies" the composite.
"""

from __future__ import annotations

import pytest

from signet.common import constants as C
from signet.common.schemas import SliceScores, SubmissionScore
from signet.scoring.aggregate import composite, generalization_score
from signet.scoring.emissions import arena_weights, compute_emissions, undistributed
from signet.scoring.grounding import derangement, grounding_ratio, passes_grounding_gate


def make_score(
    hotkey: str = "hk",
    main_bleurt: float = 0.55,
    canary_bleurt: float = 0.50,
    canary_chrf: float = 25.0,
    canary_chrf_deranged: float = 5.0,
) -> SubmissionScore:
    score = SubmissionScore(hotkey=hotkey)
    for name, n in C.SLICE_SIZES.items():
        if name == C.CANARY_SLICE:
            score.slices[name] = SliceScores(
                name, n, 8.0, canary_chrf, canary_bleurt, 0.4, canary_chrf_deranged, 0.05
            )
        else:
            score.slices[name] = SliceScores(name, n, 12.0, 30.0, main_bleurt, 0.5, 3.0, 0.05)
    return composite(score)


class TestDerangement:
    def test_has_no_fixed_points(self):
        for n in (2, 3, 10, 300):
            perm = derangement(n, seed=7)
            assert sorted(perm) == list(range(n))
            assert all(i != v for i, v in enumerate(perm))

    def test_is_reproducible(self):
        # Consensus depends on every validator deranging identically, and on a
        # re-scorer months later reproducing the same denominator.
        assert derangement(300, 42) == derangement(300, 42)

    def test_differs_across_seeds(self):
        assert derangement(300, 1) != derangement(300, 2)

    def test_rejects_degenerate_size(self):
        with pytest.raises(ValueError):
            derangement(1, seed=0)


class TestGroundingGate:
    def test_bluffer_is_rejected(self):
        # Scores well in-domain, but on canary clips barely beats its own
        # deranged references: fluent register, no reading of the video.
        score = make_score(canary_chrf=6.0, canary_chrf_deranged=5.0)
        assert score.rejected
        assert score.rejection_code == "R14"
        assert score.s_total == 0.0

    def test_register_mismatch_is_penalised_not_zeroed(self):
        # This is the distinction the whole design turns on. Grounding holds,
        # so the model is reading the signing; the canary BLEURT ratio is low,
        # so it expresses it in a different idiom. That is a domain-fit penalty,
        # not fraud, and zeroing it would drive off broadly-trained miners.
        score = make_score(canary_bleurt=0.18)
        assert not score.rejected
        assert score.s_generalization < 0.5
        assert score.s_total > 0.0

    def test_epsilon_floor_blocks_infinite_ratio(self):
        # A model emitting one short token per clip can score ~0 against both
        # true and deranged references. Without the floor that is +inf and an
        # automatic pass.
        assert grounding_ratio(0.0, 0.0) < C.MIN_CANARY_GROUNDING_RATIO
        assert not passes_grounding_gate(grounding_ratio(0.0, 0.0))


class TestGeneralization:
    def test_zero_when_no_main_signal(self):
        # A model bad everywhere has a canary/main ratio near 1.0. Scoring that
        # as perfect generalization would invert the component's meaning.
        score = SubmissionScore(hotkey="hk")
        for name, n in C.SLICE_SIZES.items():
            score.slices[name] = SliceScores(name, n, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        assert generalization_score(score.slices) == 0.0

    def test_saturates_at_target(self):
        parity = make_score(main_bleurt=0.5, canary_bleurt=0.5)
        above = make_score(main_bleurt=0.5, canary_bleurt=0.9)
        assert parity.s_generalization == 1.0
        assert above.s_generalization == 1.0


class TestComposite:
    def test_weights_sum_to_one(self):
        assert pytest.approx(1.0) == C.W_TRANSLATION + C.W_GENERALIZATION
        assert pytest.approx(1.0) == C.W_BLEURT + C.W_CHRF + C.W_BLEU

    def test_bounded(self):
        assert 0.0 <= make_score().s_total <= 1.0

    def test_the_composite_is_translation_and_generalization_only(self):
        """Pose was removed: the subnet pays for English, not for keypoints."""
        score = make_score()
        expected = (
            C.W_TRANSLATION * score.s_translation
            + C.W_GENERALIZATION * score.s_generalization
        )
        assert pytest.approx(expected) == score.s_total
        assert not hasattr(score, "s_pose")


class TestEmissions:
    def test_arena_curve_decays_and_normalises(self):
        weights = arena_weights()
        assert len(weights) == C.ARENA_SIZE
        assert sum(weights) == pytest.approx(1.0)
        assert all(a > b for a, b in zip(weights, weights[1:], strict=False))

    def test_rejected_earns_nothing(self):
        good = make_score("good")
        bluffer = make_score("bluffer", canary_chrf=6.0, canary_chrf_deranged=5.0)
        weights = compute_emissions([good, bluffer])
        assert weights["bluffer"] == 0.0
        assert weights["good"] > 0.0

    def test_shortfall_is_burned_not_redistributed(self):
        # With fewer eligible submissions than arena ranks the curve is only
        # partly consumed. Renormalising would pay a two-miner round exactly
        # what a full one pays.
        weights = compute_emissions([make_score("solo")])
        assert sum(weights.values()) < 1.0
        assert undistributed(weights) > 0.0

    def test_nothing_eligible_pays_nobody(self):
        bluffer = make_score("bluffer", canary_chrf=6.0, canary_chrf_deranged=5.0)
        weights = compute_emissions([bluffer])
        assert sum(weights.values()) == 0.0
        assert undistributed(weights) == pytest.approx(1.0)
