"""Translation metrics.

Three metrics are computed over every slice, and each is also computed against
the slice's deranged references so the grounding ratio has a denominator.

BLEU and chrF come from sacrebleu with pinned settings — the defaults have
changed across releases, and a metric whose tokenisation drifts is not a
consensus metric. BLEURT is a learned model and is loaded lazily, because a
miner computing a local self-evaluation may reasonably want the cheap metrics
without pulling a checkpoint.

Every function here is pure over its inputs. Nothing reads the filesystem or the
network except the BLEURT scorer's one-time model load.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

from signet.common import constants as C

#: sacrebleu configuration, pinned. `13a` tokenisation and exponential smoothing
#: are sacrebleu's documented defaults for BLEU, stated explicitly so a library
#: upgrade cannot silently move every score on the network.
#: BLEURT batch size. Consensus, not a tuning knob: padding differs between
#: batch shapes, and so does the result in its last bits.
BLEURT_BATCH_SIZE = 16

BLEU_TOKENIZER = "13a"
BLEU_SMOOTH_METHOD = "exp"
CHRF_CHAR_ORDER = 6
CHRF_WORD_ORDER = 0
CHRF_BETA = 2


@dataclass(frozen=True)
class MetricScores:
    """Metric values over one set of (hypothesis, reference) pairs."""

    bleu: float
    chrf: float
    bleurt: float

    def get(self, name: str) -> float:
        return {"bleu": self.bleu, "chrf": self.chrf, "bleurt": self.bleurt}[name]


def quantise(value: float) -> float:
    """Round a metric to the published precision.

    Applied wherever a metric enters a decision, so a difference in the last
    bits of a BLEURT float — which two GPUs can legitimately produce — cannot
    become two validators disagreeing about a gate or a rank.
    """
    return round(float(value), C.METRIC_DECIMALS)


def corpus_bleu(hypotheses: list[str], references: list[str]) -> float:
    import sacrebleu

    return sacrebleu.corpus_bleu(
        hypotheses,
        [references],
        tokenize=BLEU_TOKENIZER,
        smooth_method=BLEU_SMOOTH_METHOD,
    ).score


def corpus_chrf(hypotheses: list[str], references: list[str]) -> float:
    import sacrebleu

    return sacrebleu.corpus_chrf(
        hypotheses,
        [references],
        char_order=CHRF_CHAR_ORDER,
        word_order=CHRF_WORD_ORDER,
        beta=CHRF_BETA,
    ).score


@functools.lru_cache(maxsize=1)
def _bleurt_scorer(checkpoint: str):
    """Load the BLEURT scorer once per process.

    Cached because a round scores up to 64 submissions across four slices, twice
    each counting the derangement — reloading a checkpoint 512 times would
    dominate the round.
    """
    import torch
    from bleurt_pytorch import BleurtForSequenceClassification, BleurtTokenizer

    tokenizer = BleurtTokenizer.from_pretrained(checkpoint)
    model = BleurtForSequenceClassification.from_pretrained(checkpoint).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return tokenizer, model


def sentence_bleurt(
    hypotheses: list[str],
    references: list[str],
    checkpoint: str = "lucadiliello/BLEURT-20",
    batch_size: int = 32,
) -> list[float]:
    """BLEURT per pair, in order."""
    import torch

    tokenizer, model = _bleurt_scorer(checkpoint)
    device = next(model.parameters()).device

    # Batching changes padding, and padding changes the result in its last
    # bits, so the batch shape is fixed by the protocol rather than tuned per
    # host, and deterministic kernels are requested. What remains — different
    # GPU architectures — is what METRIC_DECIMALS absorbs.
    torch.use_deterministic_algorithms(True, warn_only=True)
    batch_size = BLEURT_BATCH_SIZE

    out: list[float] = []
    with torch.no_grad():
        for start in range(0, len(hypotheses), batch_size):
            hyp = hypotheses[start : start + batch_size]
            ref = references[start : start + batch_size]
            enc = tokenizer(
                ref, hyp, padding="longest", truncation=True, max_length=512,
                return_tensors="pt",
            ).to(device)
            out.extend(float(x) for x in model(**enc).logits.flatten().tolist())
    return out


def corpus_bleurt(
    hypotheses: list[str],
    references: list[str],
    checkpoint: str = "lucadiliello/BLEURT-20",
    batch_size: int = 32,
) -> float:
    """Mean BLEURT over the pairs.

    BLEURT is segment-level by construction; the corpus figure is the mean, which
    is how it is reported in the literature and how the normalisation range in
    ``constants.NORM_RANGES`` is calibrated.
    """
    scores = sentence_bleurt(hypotheses, references, checkpoint, batch_size)
    return sum(scores) / max(len(scores), 1)


def sentence_scores(
    hypotheses: list[str],
    references: list[str],
    with_bleurt: bool = True,
) -> list[MetricScores]:
    """Every metric per pair, with the same pinned settings as the corpus
    figures. These feed the paired bootstrap that decides leadership."""
    import sacrebleu

    if len(hypotheses) != len(references):
        raise ValueError(
            f"{len(hypotheses)} hypotheses against {len(references)} references"
        )
    bleurts = sentence_bleurt(hypotheses, references) if with_bleurt else [0.0] * len(hypotheses)
    out: list[MetricScores] = []
    for hyp, ref, bleurt in zip(hypotheses, references, bleurts, strict=True):
        out.append(MetricScores(
            bleu=quantise(sacrebleu.sentence_bleu(
                hyp, [ref], tokenize=BLEU_TOKENIZER, smooth_method=BLEU_SMOOTH_METHOD
            ).score),
            chrf=quantise(sacrebleu.sentence_chrf(
                hyp, [ref], char_order=CHRF_CHAR_ORDER, word_order=CHRF_WORD_ORDER, beta=CHRF_BETA
            ).score),
            bleurt=quantise(bleurt),
        ))
    return out


def score_all(
    hypotheses: list[str],
    references: list[str],
    with_bleurt: bool = True,
) -> MetricScores:
    """Compute every metric over one aligned set of pairs."""
    if len(hypotheses) != len(references):
        raise ValueError(
            f"{len(hypotheses)} hypotheses against {len(references)} references"
        )
    return MetricScores(
        bleu=quantise(corpus_bleu(hypotheses, references)),
        chrf=quantise(corpus_chrf(hypotheses, references)),
        bleurt=quantise(corpus_bleurt(hypotheses, references)) if with_bleurt else 0.0,
    )


def normalise(name: str, value: float) -> float:
    """Min-max normalise a raw metric into [0, 1] against its published range.

    Ranges are fixed in the subnet specification so scores stay comparable
    across rounds as the held-out set rotates. Clamping at the top means a
    genuine advance past the published ceiling stops being rewarded, which is
    why the ceilings sit above the best known result rather than at it.
    """
    low, high = C.NORM_RANGES[name]
    if high <= low:
        raise ValueError(f"degenerate normalisation range for {name!r}")
    return max(0.0, min(1.0, (value - low) / (high - low)))
