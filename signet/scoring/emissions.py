"""Emission weights.

Two phases, following the SN59 structure adapted to an artifact competition.

**Qualifying pool (25%).** Split across every submission that passed all gates
and cleared the score floor, in proportion to score. This is what keeps a
competent honest miner paid even when they are not winning, and it is the
difference between a research field that participates for months and one that
leaves after two weeks of finishing fourth.

**Arena (75%).** Split across the top ranks on an exponential decay, so the
marginal reward for actually improving the model stays large.

Rejected submissions receive nothing and are excluded from both phases. A
rejection is a rejection: paying a share of the qualifying pool to a submission
that failed a gate would make the gates advisory.
"""

from __future__ import annotations

import math

from signet.common import constants as C
from signet.common.schemas import SubmissionScore


def arena_weights(n_ranks: int = C.ARENA_SIZE) -> list[float]:
    """Normalised exponential decay across arena ranks, best first."""
    raw = [math.exp(-C.ARENA_DECAY * rank) for rank in range(n_ranks)]
    total = sum(raw)
    return [w / total for w in raw]


def qualifying_weights(scores: dict[str, float]) -> dict[str, float]:
    """Score-proportional split of the qualifying pool."""
    total = sum(scores.values())
    if total <= 0:
        return {hotkey: 0.0 for hotkey in scores}
    return {hotkey: score / total for hotkey, score in scores.items()}


def compute_emissions(submissions: list[SubmissionScore]) -> dict[str, float]:
    """Final per-hotkey emission weights, summing to 1.0 over paid miners.

    Returns weights for every submission, including zeros, so the caller can set
    an explicit weight for each hotkey rather than relying on absence to mean
    zero. If nothing qualifies the result is all zeros, and the caller is
    expected to burn rather than distribute — a round with no valid submission
    should not pay anyone.
    """
    weights: dict[str, float] = {s.hotkey: 0.0 for s in submissions}

    eligible = [
        s for s in submissions
        if not s.rejected and s.s_total >= C.QUALIFYING_SCORE_FLOOR
    ]
    if not eligible:
        return weights

    qualifying = qualifying_weights({s.hotkey: s.s_total for s in eligible})
    for hotkey, share in qualifying.items():
        weights[hotkey] += C.QUALIFYING_POOL_SHARE * share

    ranked = sorted(eligible, key=lambda s: s.s_total, reverse=True)
    curve = arena_weights()
    for rank, submission in enumerate(ranked[: C.ARENA_SIZE]):
        weights[submission.hotkey] += C.ARENA_SHARE * curve[rank]

    # With fewer than ARENA_SIZE eligible submissions the decay curve is only
    # partially consumed, so the distributed total falls short of 1.0.
    # Renormalising would silently pay a two-miner round the same as a full one;
    # instead the shortfall stays undistributed and the caller burns it.
    return weights


def undistributed(weights: dict[str, float]) -> float:
    """Share of the round's emissions that no miner earned."""
    return max(0.0, 1.0 - sum(weights.values()))
