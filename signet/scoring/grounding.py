"""The grounding ratio, and the derangement it is measured against.

A model that never looks at the video can still score well. Sign-language
corpora are dense with shared scaffolding — instructional footage is full of
constructions like "so you're going to want to" — and a language model that has
learned the register collects n-gram precision on every clip without watching
any of them. No translation metric distinguishes that model from one that is
actually translating, because both produce fluent, plausible, in-domain English.

The grounding ratio separates them. Score the model's own hypotheses twice:
against the true references, and against a derangement of those same
references. The second number is what the register alone is worth. The ratio is
the part attributable to reading the video.

    G = M(hypotheses, true references) / M(hypotheses, deranged references)

Two properties make this usable as a consensus gate:

* It needs no extra model, no held-out probe set and no second inference pass.
  The denominator is computed from outputs the validator already has.
* It is reproducible. The derangement is a permutation seeded from the round
  id and the slice name, so every validator scoring the same round permutes identically, and
  anyone re-scoring the round months later gets the same denominator.

The ratio is only meaningful over a topically diverse clip set. On clips drawn
from a single source video the deranged references match nearly as well as the
true ones and the ratio collapses toward 1.0 for every model, honest or not.
Held-out slices are built to be diverse for this reason; see
``signet.holdout.corpus``.
"""

from __future__ import annotations

import random

from signet.common import constants as C


def derangement(n: int, seed: int) -> list[int]:
    """A permutation of ``range(n)`` with no fixed point.

    A plain shuffle is not sufficient: it leaves roughly one clip in e matched to
    its own reference, which inflates the denominator and makes the gate leakier
    the larger the slice. Sattolo's algorithm produces a uniformly random cyclic
    permutation, which is deranged by construction, in one pass.

    Determinism is a consensus requirement here, so the RNG is a private
    ``random.Random`` seeded explicitly rather than the module-global one.
    """
    if n < 2:
        # A single clip cannot be deranged. Callers must treat this as "no
        # grounding measurement available" rather than as a passing ratio.
        raise ValueError(f"cannot derange {n} items; need at least 2")

    rng = random.Random(seed)
    items = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)  # strictly below i, which is what makes it cyclic
        items[i], items[j] = items[j], items[i]
    return items


def derangement_seed(round_id: int, slice_name: str) -> int:
    """Seed for a round's derangement of one slice.

    Derived from the round and the slice name so that different slices in the
    same round do not share a permutation, while every validator and every later
    re-scorer derives the same one without coordination.
    """
    return (round_id * 0x9E3779B1 + sum(slice_name.encode())) % (2**31)


def deranged_references(references: list[str], round_id: int, slice_name: str) -> list[str]:
    """Reorder references so no clip is paired with its own."""
    order = derangement(len(references), derangement_seed(round_id, slice_name))
    return [references[i] for i in order]


def grounding_ratio(true_score: float, deranged_score: float) -> float:
    """Ratio of a metric against true references to the same against deranged ones.

    The epsilon floor keeps a model whose deranged score rounds to zero from
    producing an infinite ratio and passing trivially. That case is real: a model
    emitting a single short token per clip can score ~0 against both.
    """
    return true_score / max(deranged_score, C.GROUNDING_EPSILON)


def passes_grounding_gate(canary_ratio: float) -> bool:
    """Whether a submission clears the hard grounding gate.

    This is the anti-lookup and anti-bluffing mechanism and it is absolute. A
    model that cannot beat its own language prior by the threshold factor on
    unseen conditions is not translating, whatever its headline metrics say.
    """
    return canary_ratio >= C.MIN_CANARY_GROUNDING_RATIO
