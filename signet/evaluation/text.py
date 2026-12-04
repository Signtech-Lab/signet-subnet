"""Cleaning a model's translation, and the gates one clip's output must pass.

A clip whose output fails a gate scores 0 without being shown to a metric. The
gates catch what metrics are known to reward wrongly: chrF weights recall twice
as heavily as precision, so an over-long output collects n-grams it should not,
and a looped phrase can do the same. MetricX handles empty and unrelated output
itself, but the gates make those cases cheap and certain.

MetricX reads one string, ``source: ... candidate: <hyp> reference: <ref>``,
and nothing marks where the hypothesis ends. An output that writes those labels
itself (``<hyp> reference: <hyp> source:``) makes MetricX read a second,
matching reference, and a poor translation gains about 11 points that way, so
an output containing any of the labels scores 0.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from signet.common import constants as C

#: Why a clip's output scored 0.
EMPTY = "empty"
TOO_SHORT = "too_short"
TOO_LONG = "too_long"
REPETITIVE = "repetitive"
METRIC_LABELS = "metric_labels"
NOT_GROUNDED = "not_grounded"

#: MetricX's input labels, as an output might spell them after cleaning and
#: case folding (NFKC already turns a full-width colon into ``:``). Matched
#: anywhere, glued to other letters too: the tokenizer may still split a label
#: out of ``xreference:``, and an English sentence almost never has one.
_LABEL = re.compile(r"(?:source|candidate|reference)\s*:")


#: Character categories turned into spaces: control, format, surrogate and
#: private-use characters. Unassigned (Cn) is left alone on purpose: what is
#: unassigned depends on the Unicode version of the validator's Python, and a
#: character new in one version must not be a space on one validator and a
#: letter on another.
_SPACED = frozenset({"Cc", "Cf", "Cs", "Co"})


def clean(text: str) -> str:
    """NFKC, control characters to spaces, runs of whitespace to one space, trimmed."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(" " if unicodedata.category(ch) in _SPACED else ch for ch in text)
    return " ".join(text.split())


def truncate_utf8(text: str, max_bytes: int) -> str:
    """The longest prefix of ``text`` that fits in ``max_bytes`` bytes of UTF-8.

    Anything that is not valid Unicode (a lone surrogate from a decoder using
    ``surrogateescape``) becomes ``?`` rather than an exception, so one model's
    odd output cannot stop a round being scored.
    """
    raw = text.encode("utf-8", errors="replace")
    return raw[:max_bytes].decode("utf-8", errors="ignore")


def words(text: str) -> list[str]:
    return text.split()


def same_output_key(text: str) -> str:
    """What two outputs must share to count as the same translation."""
    return clean(text).casefold()


def has_loop(text: str, n: int = C.GATE_REPEAT_NGRAM, limit: int = C.GATE_REPEAT_LIMIT) -> bool:
    """Whether one word n-gram appears ``limit`` times or more (case-insensitive)."""
    tokens = [w.casefold() for w in words(text)]
    if len(tokens) < n:
        return False
    counts = Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return max(counts.values()) >= limit


def has_metric_labels(text: str) -> bool:
    """Whether an output contains ``source:``, ``candidate:`` or ``reference:``."""
    return _LABEL.search(text.casefold()) is not None


def clip_gate(hypothesis: str, reference: str, *,
              min_ratio: float = C.GATE_MIN_LENGTH_RATIO,
              max_ratio: float = C.GATE_MAX_LENGTH_RATIO,
              slack_words: int = C.GATE_MAX_LENGTH_SLACK_WORDS,
              repeat_ngram: int = C.GATE_REPEAT_NGRAM,
              repeat_limit: int = C.GATE_REPEAT_LIMIT) -> str | None:
    """Why this output scores 0, or None when it goes to the metrics.

    Both strings are expected cleaned (``clean``). The thresholds are the
    round's settings (``signet.evaluation.policy``).
    """
    if not hypothesis:
        return EMPTY
    if has_metric_labels(hypothesis):
        return METRIC_LABELS
    n_hyp, n_ref = len(words(hypothesis)), len(words(reference))
    if n_hyp < min_ratio * n_ref:
        return TOO_SHORT
    if n_hyp > max_ratio * n_ref + slack_words:
        return TOO_LONG
    if has_loop(hypothesis, repeat_ngram, repeat_limit):
        return REPETITIVE
    return None
