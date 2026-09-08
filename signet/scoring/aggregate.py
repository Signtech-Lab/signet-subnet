"""Composite scoring.

Turns per-slice metric values into the single number a round ranks on:

    S_total = 0.70 * S_translation + 0.30 * S_generalization

subject to the grounding gate, which zeroes the whole composite rather than
contributing to it.

The one design decision worth restating here, because it is the one an
implementer is most likely to "simplify" away: the generalization term is graded
and the grounding gate is absolute, and they must not be merged.

A model that memorised the held-out set and a model that is strong but phrases
things in a different idiom both show a depressed canary-to-main ratio. They are
different failures. The memorised one also collapses its grounding ratio,
because an unseen clip returns nothing from the lookup and it falls back on its
language prior — the gate catches it. The broadly-trained one keeps its grounding
ratio while its canary ratio falls, and zeroing it would drive off exactly the
miners this subnet exists to attract. Grounding identifies fraud; generalization
prices domain fit.
"""

from __future__ import annotations

from signet.common import constants as C
from signet.common.schemas import SliceScores, SubmissionScore
from signet.scoring.grounding import grounding_ratio, passes_grounding_gate
from signet.scoring.metrics import MetricScores, normalise


def weighted_by_clips(slices: dict[str, SliceScores], metric: str) -> float:
    """Clip-weighted mean of one metric across the main slices.

    Weighted by clip count rather than averaged over slices, so the composite
    reflects the round's actual clip mix. Averaging over slices would give the
    60-clip conversational slice the same influence as the 120-clip studio slice
    and quietly change what the subnet optimises for whenever the mix is retuned.
    """
    total_clips = 0
    total = 0.0
    for name in C.MAIN_SLICES:
        s = slices.get(name)
        if s is None or s.n_clips == 0:
            continue
        total += getattr(s, metric) * s.n_clips
        total_clips += s.n_clips
    return total / total_clips if total_clips else 0.0


def translation_score(slices: dict[str, SliceScores]) -> float:
    """S_translation over the main slices, normalised and weighted."""
    return (
        C.W_BLEURT * normalise("bleurt", weighted_by_clips(slices, "bleurt"))
        + C.W_CHRF * normalise("chrf", weighted_by_clips(slices, "chrf"))
        + C.W_BLEU * normalise("bleu", weighted_by_clips(slices, "bleu"))
    )


def generalization_score(slices: dict[str, SliceScores]) -> float:
    """S_generalization from the canary-to-main BLEURT ratio.

    Saturates at the target ratio rather than at parity: a model doing as well on
    canary conditions as on the main slices is doing everything this component
    asks, and rewarding it further for exceeding the main slices would pay for
    noise on a 30-clip measurement.
    """
    canary = slices.get(C.CANARY_SLICE)
    if canary is None or canary.n_clips == 0:
        return 0.0

    main_bleurt = weighted_by_clips(slices, "bleurt")
    if main_bleurt <= 0:
        # No signal on the main slices means there is nothing to generalise from.
        # Scoring 1.0 here for a model that is bad everywhere would invert the
        # component's meaning.
        return 0.0

    ratio = canary.bleurt / main_bleurt
    return max(0.0, min(1.0, ratio / C.GENERALIZATION_TARGET_RATIO))


def canary_grounding(slices: dict[str, SliceScores]) -> float:
    """Grounding ratio on the canary slice, using the configured metric."""
    canary = slices.get(C.CANARY_SLICE)
    if canary is None or canary.n_clips < 2:
        return 0.0
    true_score = getattr(canary, C.GROUNDING_METRIC)
    deranged = getattr(canary, f"{C.GROUNDING_METRIC}_deranged")
    return grounding_ratio(true_score, deranged)


def main_grounding(slices: dict[str, SliceScores]) -> float:
    """Grounding ratio over the main slices. Published, not gated on.

    Useful to a miner debugging why a submission was rejected: a high main ratio
    with a low canary ratio says the model works and does not transfer, which is
    a different problem from a low ratio everywhere.
    """
    true_score = weighted_by_clips(slices, C.GROUNDING_METRIC)
    deranged = weighted_by_clips(slices, f"{C.GROUNDING_METRIC}_deranged")
    return grounding_ratio(true_score, deranged)



def clip_quality(metrics: MetricScores) -> float:
    """Translation quality of one clip, on the S_translation weights.

    The per-clip figure the paired bootstrap resamples. Same metrics, same
    normalisation and the same weights as the corpus-level term, so a
    leadership test is a test on the thing the leaderboard ranks by.
    """
    return (
        C.W_BLEURT * normalise("bleurt", metrics.bleurt)
        + C.W_CHRF * normalise("chrf", metrics.chrf)
        + C.W_BLEU * normalise("bleu", metrics.bleu)
    )


def composite(score: SubmissionScore) -> SubmissionScore:
    """Fill in every derived field on a scored submission, in place.

    Expects ``score.slices`` populated. Returns the
    same object so callers can chain.
    """
    score.s_translation = translation_score(score.slices)
    score.s_generalization = generalization_score(score.slices)
    score.grounding_ratio_canary = canary_grounding(score.slices)
    score.grounding_ratio_main = main_grounding(score.slices)

    if not passes_grounding_gate(score.grounding_ratio_canary):
        # Recorded as a rejection rather than a zero score so the published
        # record says why, and so the submission is excluded from both emission
        # phases rather than merely ranked last.
        score.rejected = True
        score.rejection_code = "R14"
        score.rejection_detail = (
            f"canary grounding ratio {score.grounding_ratio_canary:.2f} "
            f"below floor {C.MIN_CANARY_GROUNDING_RATIO}"
        )
        score.s_total = 0.0
        return score

    score.s_total = (
        C.W_TRANSLATION * score.s_translation
        + C.W_GENERALIZATION * score.s_generalization
    )
    return score
