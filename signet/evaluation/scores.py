"""chrF, one clip's score, and a model's score.

    q = SCORE_W_METRICX * 4 * (25 - MetricX) + SCORE_W_CHRF * chrF        (0..100)

MetricX and chrF are rounded to CLIP_METRIC_DECIMALS first, so every validator
computes q from the same two numbers; a model's score is the mean q over the
round's clips, rounded to MODEL_SCORE_DECIMALS. A clip that failed a gate counts
as q = 0 in that mean.

Grounding: the same q is computed for the clip's output against a few other
clips' references (``distractors``). A clip whose q against its own reference
does not beat every one of those scores 0: an output that would score as well
against any sentence of the round is not a translation of its clip.
"""

from __future__ import annotations

from collections.abc import Sequence

from signet.common import constants as C

#: MetricX's range: 0 is a perfect translation, 25 the worst.
METRICX_WORST = 25.0

#: chrF's default parameters (the round's settings may change them).
CHRF_CHAR_ORDER = C.CHRF_CHAR_ORDER
CHRF_WORD_ORDER = C.CHRF_WORD_ORDER
CHRF_BETA = C.CHRF_BETA


def chrf(hypothesis: str, reference: str, *, char_order: int = CHRF_CHAR_ORDER,
         word_order: int = CHRF_WORD_ORDER, beta: int = CHRF_BETA) -> float:
    """Sentence-level chrF, 0..100."""
    import sacrebleu

    return sacrebleu.sentence_chrf(hypothesis, [reference], char_order=char_order,
                                   word_order=word_order, beta=beta).score


def round_metric(value: float, decimals: int = C.CLIP_METRIC_DECIMALS) -> float:
    return round(float(value), decimals)


def clip_score(metricx: float, chrf_value: float, *,
               w_metricx: float = C.SCORE_W_METRICX) -> float:
    """One clip's score from its (rounded) MetricX and chrF, 0..100.

    chrF's weight is ``1 - w_metricx``.
    """
    metricx = min(max(metricx, 0.0), METRICX_WORST)
    chrf_value = min(max(chrf_value, 0.0), 100.0)
    w_chrf = round(1.0 - w_metricx, 12)
    return w_metricx * 4.0 * (METRICX_WORST - metricx) + w_chrf * chrf_value


def distractors(references: Sequence[str], k: int) -> list[list[int]]:
    """For each clip, the clips whose references its output must score below.

    The next ``k`` clips in the round's order (wrapping around) whose reference
    differs, case-insensitively, from this clip's and from each other's. Fewer
    when the round has fewer distinct references. The round's order is fixed
    by the owner before any model exists, so no miner chooses its distractors.
    """
    keys = [r.casefold() for r in references]
    n = len(keys)
    chosen: list[list[int]] = []
    for i in range(n):
        picked: list[int] = []
        seen = {keys[i]}
        for step in range(1, n):
            if len(picked) >= k:
                break
            j = (i + step) % n
            if keys[j] not in seen:
                picked.append(j)
                seen.add(keys[j])
        chosen.append(picked)
    return chosen


def model_score(clip_scores: Sequence[float], decimals: int = C.MODEL_SCORE_DECIMALS) -> float:
    """The mean clip score, rounded. A model with no clips scores 0."""
    if not clip_scores:
        return 0.0
    return round(sum(clip_scores) / len(clip_scores), decimals)
