"""The model gate on outputs, the round's winner, and the weight vector with the burn.

One winner per round, from that round's models only. A valid model is eligible
when its score is above ``MIN_WINNING_SCORE`` and at or below
``MAX_WINNING_SCORE``; the ceiling drops models whose score is too high to be
honest translation (the mark of one that memorised the public evaluation
corpus). The highest score among eligible models wins; scores within
``TIE_EPSILON`` of the best are a tie, which goes to the earliest receipt (the
API's ``completed_at``, then hotkey). The epsilon exists so a difference in a
metric's last bits between two validators' GPUs cannot hand the round to
different models; it is not a noise margin.

Weights: the winner gets ``1 - burn_rate`` and ``burn_uid`` gets ``burn_rate``
(both settings of the round). With no winner (no valid model, or a winner no
longer on the metagraph) ``burn_uid`` gets everything. A void round decides nothing and sets no weights.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from signet.common import constants as C
from signet.evaluation.text import same_output_key

SAME_OUTPUT = "same_output"

_LATEST = datetime.max.replace(tzinfo=timezone.utc)


def most_repeated_output(outputs: Sequence[str]) -> tuple[str, int]:
    """The translation the model gave most often, and on how many clips."""
    if not outputs:
        return "", 0
    key, count = Counter(same_output_key(o) for o in outputs).most_common(1)[0]
    return key, count


def same_output_gate(outputs: Sequence[str], *, limit: int = C.SAME_OUTPUT_LIMIT) -> str | None:
    """Why the model is out for repeating itself across clips, or None."""
    text, count = most_repeated_output(outputs)
    if count >= limit:
        shown = repr(text[:60]) if text else "an empty output"
        return f"{SAME_OUTPUT}: {shown} on {count} of {len(outputs)} clips"
    return None


def receipt_time(value: str | None) -> datetime:
    """A receipt's ``completed_at``; a missing one sorts last."""
    if not value:
        return _LATEST
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class Candidate:
    hotkey: str
    completed_at: str | None
    score: float


def receipt_order(candidates: Sequence[Candidate]) -> list[Candidate]:
    return sorted(candidates, key=lambda c: (receipt_time(c.completed_at), c.hotkey))


def pick_winner(candidates: Sequence[Candidate], *, min_score: float = C.MIN_WINNING_SCORE,
                max_score: float = C.MAX_WINNING_SCORE,
                tie_epsilon: float = C.TIE_EPSILON) -> Candidate | None:
    """The round's winner among valid models, or None.

    A model wins only if ``min_score < score <= max_score``: the ceiling leaves
    out a model scoring higher than honest translation reaches, so the round
    goes to the best model at or below it instead of to a memoriser.
    """
    eligible = [c for c in candidates if min_score < c.score <= max_score + 1e-9]
    if not eligible:
        return None
    best = max(c.score for c in eligible)
    tied = [c for c in eligible if best - c.score <= tie_epsilon + 1e-9]
    return receipt_order(tied)[0]


def weight_vector(winner_hotkey: str | None, uid_of: Mapping[str, int], *,
                  burn_rate: float = C.BURN_RATE, burn_uid: int = C.BURN_UID) -> dict[int, float]:
    """UID -> weight for one round. Always sums to 1."""
    uid = uid_of.get(winner_hotkey) if winner_hotkey else None
    if uid is None or burn_rate >= 1.0:
        return {burn_uid: 1.0}
    weights = {uid: 1.0 - burn_rate}
    if burn_rate > 0.0:
        weights[burn_uid] = weights.get(burn_uid, 0.0) + burn_rate
    return weights
