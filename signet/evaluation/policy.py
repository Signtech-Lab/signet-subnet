"""The values a round is scored with, from the owner's settings for that round.

The owner tunes these on the dashboard (time limit, translation cap, metric
weight and parameters, MetricX checkpoint and pinned files, clip and model
gates, grounding distractors, weight magnitude cap, Unicode version, rounding,
minimum winning score, tie margin, burn UID and rate). The API freezes the
version in force when a round opens and signs it into the round's model
listing; ``signet validator sync`` checks the signature and writes it to
``rounds/<round>/settings.json``. Every validator therefore scores a round with
the same values, and a change never applies to a round already running.

Bounds are checked here as well as by the API (``signet.submission.settings``),
so a compromised API can at worst choose values inside them. The burn UID must
also be the subnet owner's UID on the chain, which ``RoundResult.weights``
checks whatever the settings say.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

from signet.submission.settings import (
    SCORING_DEFAULTS,
    SCORING_FIELDS,
    SettingsError,
    check_scoring,
)

SETTINGS_FILE = "settings.json"


@dataclass(frozen=True)
class ScoringPolicy:
    eval_time_limit_seconds: int
    max_translation_bytes: int
    score_weight_metricx: float
    min_winning_score: float
    tie_epsilon: float
    burn_rate: float
    gate_min_length_ratio: float
    gate_max_length_ratio: float
    gate_max_length_slack_words: int
    gate_repeat_ngram: int
    gate_repeat_limit: int
    same_output_limit: int
    grounding_distractors: int
    clip_metric_decimals: int
    model_score_decimals: int
    max_abs_weight: float
    unicode_version: str
    burn_uid: int
    metricx_checkpoint: str
    metricx_tokenizer: str
    metricx_max_input_tokens: int
    metricx_files_sha256: dict[str, str]
    chrf_char_order: int
    chrf_word_order: int
    chrf_beta: int

    @property
    def score_weight_chrf(self) -> float:
        # Rounded so 1 - 0.7 is 0.3, not 0.30000000000000004.
        return round(1.0 - self.score_weight_metricx, 12)

    def to_dict(self) -> dict:
        return {f.name: (dict(getattr(self, f.name)) if f.name == "metricx_files_sha256"
                         else getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def defaults(cls) -> ScoringPolicy:
        return cls.from_dict(SCORING_DEFAULTS)

    @classmethod
    def from_dict(cls, doc: object) -> ScoringPolicy:
        """From the scoring fields of a settings document, bounds-checked."""
        return cls(**check_scoring(doc))

    @classmethod
    def load(cls, round_dir: Path) -> ScoringPolicy:
        """The policy ``signet validator sync`` stored for a round."""
        doc = json.loads((round_dir / SETTINGS_FILE).read_text(encoding="utf-8"))
        return cls.from_dict(doc.get("settings"))


assert tuple(f.name for f in fields(ScoringPolicy)) == SCORING_FIELDS
__all__ = ["SETTINGS_FILE", "ScoringPolicy", "SettingsError"]
