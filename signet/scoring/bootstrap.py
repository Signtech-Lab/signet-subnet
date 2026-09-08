"""Paired bootstrap significance for leadership changes.

A one- or two-point metric difference over 300 clips is noise. Without a
significance requirement the leaderboard reorders every round on sampling
variation, emissions look arbitrary to miners, and the subnet pays a different
team each day for no measurable improvement.

So rank order is computed on the composite score, but the *leader* changes only
when a challenger's advantage is significant under a paired bootstrap over the
round's clips. Paired, not independent: both systems were scored on the same
clips, and the per-clip difference has far lower variance than either system's
absolute score. Testing the difference directly is what makes 300 clips enough
to resolve a real gap.
"""

from __future__ import annotations

import random

from signet.common import constants as C


def paired_bootstrap_p_value(
    challenger: list[float],
    incumbent: list[float],
    resamples: int = C.BOOTSTRAP_RESAMPLES,
    seed: int = 0,
) -> float:
    """One-sided p-value that the challenger's mean exceeds the incumbent's.

    Both lists are per-clip scores over the same clips in the same order.
    Resampling clip indices (not scores independently) preserves the pairing.

    The returned value is the fraction of resamples in which the challenger's
    observed advantage vanished. Small means the advantage held up.
    """
    if len(challenger) != len(incumbent):
        raise ValueError(
            f"paired test needs equal lengths: {len(challenger)} vs {len(incumbent)}"
        )
    n = len(challenger)
    if n == 0:
        return 1.0

    deltas = [c - i for c, i in zip(challenger, incumbent, strict=True)]
    observed = sum(deltas) / n
    if observed <= 0:
        return 1.0  # no advantage to test

    # Centre the deltas so the resampling distribution is under the null
    # hypothesis of no difference. Resampling the uncentred deltas would test
    # whether the advantage is nonzero in the sample, which it is by
    # construction, and would report significance for any positive difference.
    centred = [d - observed for d in deltas]

    # One generator drawn sequentially across all resamples. Seeding a fresh
    # generator per resample would also be reproducible, but consecutive seeds
    # produce correlated Mersenne Twister streams, which biases the tail of the
    # distribution — precisely the part the p-value is read off.
    rng = random.Random(seed)
    at_least_as_extreme = 0
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += centred[rng.randrange(n)]
        if total / n >= observed:
            at_least_as_extreme += 1

    return at_least_as_extreme / resamples


def challenger_wins(
    challenger: list[float],
    incumbent: list[float],
    alpha: float = C.BOOTSTRAP_ALPHA,
    seed: int = 0,
) -> bool:
    """Whether a challenger's advantage justifies taking the lead."""
    return paired_bootstrap_p_value(challenger, incumbent, seed=seed) < alpha


def resolve_leader(
    ranked_hotkeys: list[str],
    per_clip_scores: dict[str, list[float]],
    previous_leader: str | None,
    seed: int = 0,
) -> str | None:
    """Who leads this round, applying the stability requirement.

    ``ranked_hotkeys`` is ordered best-first by composite score. The top-ranked
    submission takes the lead only if it beats the previous leader significantly;
    otherwise the previous leader keeps it. A previous leader that is absent this
    round — deregistered, rejected, or simply not resubmitted — cannot defend, so
    the new top rank takes over uncontested.
    """
    if not ranked_hotkeys:
        return None

    top = ranked_hotkeys[0]
    if previous_leader is None or previous_leader == top:
        return top
    if previous_leader not in per_clip_scores or top not in per_clip_scores:
        return top

    if challenger_wins(per_clip_scores[top], per_clip_scores[previous_leader], seed=seed):
        return top
    return previous_leader
