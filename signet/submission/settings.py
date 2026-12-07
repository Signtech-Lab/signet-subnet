"""The settings the owner can change while the network is running.

One document holds every value an owner may tune: the fee, the accepted
architectures, the size and parameter limits, the upload windows, how
validators score a round (time limit, metric and its pinned files, weights,
gates, rounding, tie margin, burn UID and rate), and the timeline of a round's
evaluation data.
The API stores every version it has ever had and never edits one, so what
applied to any past submission or round can always be shown. Only the owner
posts versions: through the owner page of the dashboard (password) or the
signed admin route (``signet owner settings --post``).

The fee is **burned**: the miner's coldkey calls ``SubtensorModule.burn_alpha``
on its own stake, so the alpha is destroyed rather than paid to anyone, and no
setting names a destination.

Validators score each round with the version frozen for it, which the API signs
and sends with the round's models, and they check every bound here themselves,
so a compromised API can at worst choose values inside the bounds. Two rules
hold whatever the settings say: the burn UID must be the subnet owner's UID
(validators read it from the chain), and the feature extractors and the round
length are fixed in code (``signet.common.constants`` says why).

Two timing rules make a change predictable for miners:

* **Notice.** A new version takes effect no sooner than ``NOTICE_SECONDS`` after
  it is posted, so nobody pays one fee and is judged against another. The one
  exception is a version whose only difference from the one in force is
  ``submissions_open``: closing (or reopening) intake is an emergency control and
  applies at once.
* **Supersession.** The version in force at a moment is the highest-numbered one
  whose ``effective_from`` has passed. A version posted later therefore wins over
  an older one still waiting to take effect, which is what an owner who posts a
  correction expects.

Which version governs what:

* the **fee** amount is the one in force at the payment's block;
* ``submissions_open`` and the upload windows are the ones in force now;
* **limits** (architectures, dtypes, size, parameters), **scoring** (every field
  in ``SCORING_FIELDS``) and the **evaluation-data timeline** (``EVAL_FIELDS``)
  are frozen per round: the version in force when the round opened.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass

from signet.common import constants as C
from signet.common.hashing import canonical_json
from signet.submission.architecture import ID_PATTERN
from signet.submission.safetensors import FLOAT_DTYPES

SETTINGS_FORMAT = "signet-settings/3"
#: The format before the scoring fields existed; read with the defaults.
LEGACY_FORMAT = "signet-settings/1"
#: The format whose fee was a transfer to ``fee_hotkey``/``fee_coldkey``. Read
#: with those two fields dropped and every later field at its default.
TRANSFER_FORMAT = "signet-settings/2"
#: Fields /2 had that /3 does not.
DROPPED_FIELDS = ("fee_hotkey", "fee_coldkey")

#: Minimum delay between posting a version and it taking effect.
NOTICE_SECONDS = 3600

#: The fields that may change without notice.
IMMEDIATE_FIELDS = frozenset({"submissions_open"})

RAO_PER_ALPHA = 1_000_000_000

#: Bounds for every integer field: (minimum, maximum), both inclusive.
BOUNDS: dict[str, tuple[int, int]] = {
    "fee_alpha_rao": (1, 10**18),
    "max_model_bytes": (1 << 20, 1 << 40),
    "max_parameters": (1, 10**13),
    "eval_time_limit_seconds": (60, 7 * 86400),
    "payment_max_age_seconds": (300, 86400),
    # Cloudflare caps a temporary credential at seven days.
    "upload_credential_ttl_seconds": (900, 7 * 86400),
    "complete_grace_seconds": (0, 6 * 3600),
    # MetricX reads at most metricx_max_input_tokens tokens of hypothesis plus
    # reference and cuts from the end, where the reference is. A limit above
    # what that leaves room for is refused (see METRICX_ROOM).
    "max_translation_bytes": (64, 2048),
    "gate_max_length_slack_words": (0, 100),
    "gate_repeat_ngram": (1, 10),
    "gate_repeat_limit": (2, 100),
    "same_output_limit": (2, 30),
    "grounding_distractors": (0, 10),
    "clip_metric_decimals": (0, 6),
    "model_score_decimals": (0, 6),
    "burn_uid": (0, 65535),
    "metricx_max_input_tokens": (1024, 4096),
    "chrf_char_order": (1, 10),
    "chrf_word_order": (0, 4),
    "chrf_beta": (1, 5),
    # Below NOTICE_SECONDS, so every version that applies to a round is already
    # posted when the owner job commits it.
    "eval_prepare_lead_seconds": (60, NOTICE_SECONDS - 600),
    "eval_data_delay_seconds": (600, 86400),
    "eval_decision_margin_seconds": (600, 6 * 3600),
    "eval_void_after_seconds": (600, 86400),
    "eval_max_bundle_bytes": (1 << 20, 64 << 30),
    "eval_upload_ttl_seconds": (300, 86400),
    "eval_download_ttl_seconds": (300, 86400),
}

#: Bounds for every real-valued field: (minimum, maximum), both inclusive. An
#: integer is accepted where a real is expected; true/false is not.
FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "score_weight_metricx": (0.0, 1.0),
    "min_winning_score": (0.0, 100.0),
    "tie_epsilon": (0.0, 10.0),
    "burn_rate": (0.0, 1.0),
    "gate_min_length_ratio": (0.0, 1.0),
    "gate_max_length_ratio": (1.0, 20.0),
    "max_abs_weight": (1.0, 1.0e9),
}

_HF_REPO = r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}"

#: Text fields: the pattern a value must match, and how to describe it.
TEXT_PATTERNS: dict[str, tuple[re.Pattern, str]] = {
    "unicode_version": (re.compile(r"^\d{1,3}\.\d{1,3}\.\d{1,3}$"), "a version such as 15.0.0"),
    "metricx_checkpoint": (re.compile(rf"^{_HF_REPO}$"), "a Hugging Face repo id (owner/name)"),
    "metricx_tokenizer": (re.compile(rf"^{_HF_REPO}$"), "a Hugging Face repo id (owner/name)"),
}

_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
#: At most this many pinned MetricX files.
MAX_PINNED_FILES = 32

#: The fields validators score a round with (see signet.evaluation.policy).
SCORING_FIELDS: tuple[str, ...] = (
    "eval_time_limit_seconds", "max_translation_bytes", "score_weight_metricx",
    "min_winning_score", "tie_epsilon", "burn_rate", "gate_min_length_ratio",
    "gate_max_length_ratio", "gate_max_length_slack_words", "gate_repeat_ngram",
    "gate_repeat_limit", "same_output_limit", "grounding_distractors",
    "clip_metric_decimals", "model_score_decimals", "max_abs_weight", "unicode_version",
    "burn_uid", "metricx_checkpoint", "metricx_tokenizer", "metricx_max_input_tokens",
    "metricx_files_sha256", "chrf_char_order", "chrf_word_order", "chrf_beta",
)

#: The timeline the owner job and the API commit, release and void a round's
#: evaluation data by.
EVAL_FIELDS: tuple[str, ...] = (
    "eval_require_commitment", "eval_prepare_lead_seconds",
    "eval_data_delay_seconds", "eval_decision_margin_seconds", "eval_void_after_seconds",
    "eval_max_bundle_bytes", "eval_upload_ttl_seconds", "eval_download_ttl_seconds",
)

#: Starting values for the scoring fields, from signet.common.constants.
SCORING_DEFAULTS: dict[str, object] = {
    "eval_time_limit_seconds": C.EVAL_TIME_LIMIT_SECONDS,
    "max_translation_bytes": C.MAX_TRANSLATION_BYTES,
    "score_weight_metricx": C.SCORE_W_METRICX,
    "min_winning_score": C.MIN_WINNING_SCORE,
    "tie_epsilon": C.TIE_EPSILON,
    "burn_rate": C.BURN_RATE,
    "gate_min_length_ratio": C.GATE_MIN_LENGTH_RATIO,
    "gate_max_length_ratio": C.GATE_MAX_LENGTH_RATIO,
    "gate_max_length_slack_words": C.GATE_MAX_LENGTH_SLACK_WORDS,
    "gate_repeat_ngram": C.GATE_REPEAT_NGRAM,
    "gate_repeat_limit": C.GATE_REPEAT_LIMIT,
    "same_output_limit": C.SAME_OUTPUT_LIMIT,
    "grounding_distractors": C.GROUNDING_DISTRACTORS,
    "clip_metric_decimals": C.CLIP_METRIC_DECIMALS,
    "model_score_decimals": C.MODEL_SCORE_DECIMALS,
    "max_abs_weight": C.MAX_ABS_WEIGHT,
    "unicode_version": C.UNICODE_VERSION,
    "burn_uid": C.BURN_UID,
    "metricx_checkpoint": C.METRICX_CHECKPOINT,
    "metricx_tokenizer": C.METRICX_TOKENIZER,
    "metricx_max_input_tokens": C.METRICX_MAX_INPUT_TOKENS,
    "metricx_files_sha256": dict(C.METRICX_FILES_SHA256),
    "chrf_char_order": C.CHRF_CHAR_ORDER,
    "chrf_word_order": C.CHRF_WORD_ORDER,
    "chrf_beta": C.CHRF_BETA,
}

#: Starting values for the evaluation-data timeline.
EVAL_DEFAULTS: dict[str, object] = {
    "eval_require_commitment": C.EVAL_REQUIRE_COMMITMENT,
    "eval_prepare_lead_seconds": C.EVAL_PREPARE_LEAD_SECONDS,
    "eval_data_delay_seconds": C.EVAL_DATA_DELAY_SECONDS,
    "eval_decision_margin_seconds": C.EVAL_DECISION_MARGIN_SECONDS,
    "eval_void_after_seconds": C.EVAL_VOID_AFTER_SECONDS,
    "eval_max_bundle_bytes": C.EVAL_MAX_BUNDLE_BYTES,
    "eval_upload_ttl_seconds": C.EVAL_UPLOAD_TTL_SECONDS,
    "eval_download_ttl_seconds": C.EVAL_DOWNLOAD_TTL_SECONDS,
}

#: Every field with a default: what a new deployment's first version starts from.
DEFAULTS: dict[str, object] = {**SCORING_DEFAULTS, **EVAL_DEFAULTS}

#: Fields added to ``signet-settings/3`` after it was first stored: a stored
#: version without one reads it at its default.
LATE_FIELDS: tuple[str, ...] = ()

#: Fields ``signet-settings/2`` versions may lack: everything added since.
_SINCE_V2 = ("grounding_distractors", *SCORING_FIELDS[SCORING_FIELDS.index("clip_metric_decimals"):],
             *EVAL_FIELDS)


def with_late_fields(doc: dict, names: tuple[str, ...] | None = None) -> dict:
    """``doc`` with any missing late field at its default."""
    names = LATE_FIELDS if names is None else names
    return {**{name: _copy(DEFAULTS[name]) for name in names}, **doc}


def _copy(value: object) -> object:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, (list, tuple)):
        return list(value)
    return value


#: One line per field, for the owner's settings page and `signet owner settings`.
FIELD_HELP: dict[str, str] = {
    "submissions_open": "Whether the API takes uploads. A change to this alone applies at once.",
    "fee_alpha_rao": "Submission fee, in rao of Signet alpha (1 alpha = 1e9 rao). The miner "
                     "burns it from its own stake (burn_alpha); never refunded.",
    "architectures": "Architecture ids accepted for upload.",
    "allowed_dtypes": "Tensor dtypes a weights file may use.",
    "max_model_bytes": "Largest weights file accepted, in bytes.",
    "max_parameters": "Most parameters a weights file may hold.",
    "eval_time_limit_seconds": "Per model: loading plus translating every clip, in seconds. "
                               "A model still running at the limit is out of the round.",
    "payment_max_age_seconds": "How old a fee burn may be when used, in seconds.",
    "upload_credential_ttl_seconds": "How long an upload credential lasts, in seconds.",
    "complete_grace_seconds": "How long after the round closes an upload may still be completed. "
                              "At most eval_data_delay_seconds - eval_decision_margin_seconds.",
    "max_translation_bytes": "Longest translation kept, in UTF-8 bytes; decoding stops here. "
                             "MetricX must have room for it and a reference as long: at most "
                             "(metricx_max_input_tokens - 16) / 1.5 bytes.",
    "score_weight_metricx": "Weight of MetricX in a clip's score; chrF gets 1 minus this.",
    "min_winning_score": "A model must score above this (0-100) to win; otherwise the burn "
                         "UID gets all the weight.",
    "tie_epsilon": "Scores within this of the best are a tie, won by the earliest receipt.",
    "burn_rate": "Share of the miner weight sent to the burn UID (the owner's UID); "
                 "the winner gets the rest. 0 to 1.",
    "gate_min_length_ratio": "A translation with fewer than this times the reference's "
                             "words scores 0 on that clip.",
    "gate_max_length_ratio": "A translation with more than this times the reference's words "
                             "(plus the slack) scores 0 on that clip.",
    "gate_max_length_slack_words": "Words allowed on top of the maximum length ratio.",
    "gate_repeat_ngram": "Size of the word n-gram the repetition gate counts.",
    "gate_repeat_limit": "A clip's translation repeating one n-gram this many times scores 0.",
    "same_output_limit": "The same translation on this many clips puts the model out of the round.",
    "grounding_distractors": "A clip's translation must score higher against its own reference "
                             "than against each of this many other references of the round, or "
                             "it scores 0 on that clip. 0 turns the check off.",
    "clip_metric_decimals": "Decimal places MetricX and chrF are rounded to per clip.",
    "model_score_decimals": "Decimal places a model's mean score is rounded to.",
    "max_abs_weight": "A model with any weight larger in magnitude than this (read as float32) "
                      "is out before it runs.",
    "unicode_version": "Unicode version validators clean translations with "
                       "(Python's unicodedata.unidata_version; 15.0.0 is Python 3.12). "
                       "Validators on another version abstain.",
    "burn_uid": "UID that receives the burn share of the weights. Validators refuse it unless "
                "the subnet owner's hotkey holds this UID.",
    "metricx_checkpoint": "Hugging Face repo of the MetricX-24 checkpoint validators convert.",
    "metricx_tokenizer": "Hugging Face repo of MetricX's tokenizer.",
    "metricx_max_input_tokens": "MetricX input is cut to this many tokens.",
    "metricx_files_sha256": "SHA-256 of every file `signet validator metricx` writes, one "
                            "name=sha256 per line. Empty: validators refuse to score.",
    "chrf_char_order": "chrF character n-gram order.",
    "chrf_word_order": "chrF word n-gram order (0 = chrF, 2 = chrF++).",
    "chrf_beta": "chrF beta: recall counts beta times as much as precision.",
    "eval_require_commitment": "Uploads for a round open only once its commitment is on record.",
    "eval_prepare_lead_seconds": "The owner job commits a round this long before it opens.",
    "eval_data_delay_seconds": "From the round's close to the release of its evaluation data.",
    "eval_decision_margin_seconds": "Time kept between the last completion and the release "
                                    "to check the last uploads.",
    "eval_void_after_seconds": "The round is void if its data is still missing this long "
                               "after the release time.",
    "eval_max_bundle_bytes": "Largest evaluation bundle the API accepts, in bytes.",
    "eval_upload_ttl_seconds": "Lifetime of the owner job's bundle upload credential.",
    "eval_download_ttl_seconds": "Lifetime of validators' download links.",
}


class SettingsError(ValueError):
    """A settings document is malformed or out of bounds."""


@dataclass(frozen=True)
class SubmissionSettings:
    submissions_open: bool
    fee_alpha_rao: int
    architectures: tuple[str, ...]
    allowed_dtypes: tuple[str, ...]
    max_model_bytes: int
    max_parameters: int
    eval_time_limit_seconds: int
    payment_max_age_seconds: int
    upload_credential_ttl_seconds: int
    complete_grace_seconds: int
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
    eval_require_commitment: bool
    eval_prepare_lead_seconds: int
    eval_data_delay_seconds: int
    eval_decision_margin_seconds: int
    eval_void_after_seconds: int
    eval_max_bundle_bytes: int
    eval_upload_ttl_seconds: int
    eval_download_ttl_seconds: int

    def to_dict(self) -> dict:
        doc = asdict(self)
        doc["architectures"] = list(self.architectures)
        doc["allowed_dtypes"] = list(self.allowed_dtypes)
        doc["metricx_files_sha256"] = dict(sorted(self.metricx_files_sha256.items()))
        return {"format": SETTINGS_FORMAT, **doc}

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict())).hexdigest()

    @property
    def fee_alpha(self) -> float:
        return self.fee_alpha_rao / RAO_PER_ALPHA

    def changed_fields(self, other: SubmissionSettings) -> set[str]:
        mine, theirs = self.to_dict(), other.to_dict()
        return {key for key in mine if mine[key] != theirs[key]}

    def needs_notice(self, in_force: SubmissionSettings | None) -> bool:
        """Whether this version, replacing ``in_force``, must wait NOTICE_SECONDS."""
        if in_force is None:
            return False
        return not self.changed_fields(in_force) <= IMMEDIATE_FIELDS

    @classmethod
    def from_dict(cls, doc: object) -> SubmissionSettings:
        if not isinstance(doc, dict):
            raise SettingsError("settings must be a JSON object")
        doc = dict(doc)
        version = doc.pop("format", SETTINGS_FORMAT)
        scoring_named = (set(SCORING_DEFAULTS) - {"eval_time_limit_seconds"}) & set(doc)
        if version == LEGACY_FORMAT and not scoring_named:
            # A version stored before scoring became a setting: it scored
            # with the defaults, so read it that way.
            doc = {**_defaults(), **_without(doc, DROPPED_FIELDS)}
        elif version == TRANSFER_FORMAT:
            # The fee used to go to an owner account; it is burned now.
            doc = with_late_fields(_without(doc, DROPPED_FIELDS), _SINCE_V2)
        elif version == SETTINGS_FORMAT:
            doc = with_late_fields(doc)
        else:
            raise SettingsError(f"settings format must be {SETTINGS_FORMAT!r}")
        names = set(cls.__dataclass_fields__)
        missing, unknown = names - doc.keys(), doc.keys() - names
        if missing or unknown:
            raise SettingsError(
                f"missing fields {sorted(missing)}, unknown fields {sorted(unknown)}"
                if missing and unknown else
                f"missing fields {sorted(missing)}" if missing else
                f"unknown fields {sorted(unknown)}"
            )

        for name in ("submissions_open", "eval_require_commitment"):
            if not isinstance(doc[name], bool):
                raise SettingsError(f"{name} must be true or false")
        for name, (low, high) in BOUNDS.items():
            value = doc[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise SettingsError(f"{name} must be an integer")
            if not low <= value <= high:
                raise SettingsError(f"{name}={value} is outside [{low}, {high}]")
        for name, (low, high) in FLOAT_BOUNDS.items():
            value = doc[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SettingsError(f"{name} must be a number")
            value = float(value)
            if not math.isfinite(value) or not low <= value <= high:
                raise SettingsError(f"{name}={value} is outside [{low:g}, {high:g}]")
            doc[name] = value
        for name, (pattern, description) in TEXT_PATTERNS.items():
            value = doc[name]
            if not isinstance(value, str) or not pattern.match(value):
                raise SettingsError(f"{name}={value!r} is not {description}")
        if doc["gate_repeat_limit"] < 2:
            raise SettingsError("gate_repeat_limit must be at least 2")
        _check_cross_fields(doc)

        architectures = doc["architectures"]
        if not isinstance(architectures, list) or not all(
            isinstance(a, str) and ID_PATTERN.match(a) for a in architectures
        ):
            raise SettingsError("architectures must be a list of architecture ids")
        if len(set(architectures)) != len(architectures):
            raise SettingsError("architectures lists an id twice")
        if doc["submissions_open"] and not architectures:
            raise SettingsError("submissions cannot be open with no architecture accepted")

        dtypes = doc["allowed_dtypes"]
        if not isinstance(dtypes, list) or not dtypes or not all(
            isinstance(d, str) for d in dtypes
        ):
            raise SettingsError("allowed_dtypes must be a non-empty list")
        unknown_dtypes = set(dtypes) - FLOAT_DTYPES
        if unknown_dtypes:
            raise SettingsError(f"allowed_dtypes may only name {sorted(FLOAT_DTYPES)}")
        if len(set(dtypes)) != len(dtypes):
            raise SettingsError("allowed_dtypes lists a dtype twice")

        pins = _pins(doc["metricx_files_sha256"])

        return cls(**{**doc, "architectures": tuple(architectures),
                          "allowed_dtypes": tuple(dtypes),
                          "metricx_files_sha256": pins})

    def scoring(self) -> dict[str, object]:
        """The fields validators score a round with."""
        return {name: _copy(getattr(self, name)) for name in SCORING_FIELDS}

    def evaluation_data(self) -> dict[str, object]:
        """The timeline a round's evaluation data is committed and released by."""
        return {name: _copy(getattr(self, name)) for name in EVAL_FIELDS}


#: The scoring fields that are text, with a pattern; the pins are a mapping.
_TEXT_SCORING = tuple(name for name in SCORING_FIELDS if name in TEXT_PATTERNS)


def check_scoring(doc: object) -> dict[str, object]:
    """The scoring fields of a settings document, checked as validators check them.

    ``doc`` may be a whole settings document or just its scoring fields. A
    field added since ``signet-settings/2`` that is missing reads at its
    default, so a round signed by an API one release behind still scores.
    """
    if not isinstance(doc, dict):
        raise SettingsError("scoring settings must be a JSON object")
    doc = with_late_fields(dict(doc), tuple(n for n in _SINCE_V2 if n in SCORING_FIELDS))
    missing = [name for name in SCORING_FIELDS if name not in doc]
    if missing:
        raise SettingsError(f"scoring settings lack {missing}")
    values: dict[str, object] = {}
    for name in SCORING_FIELDS:
        value = doc[name]
        if name in BOUNDS:
            low, high = BOUNDS[name]
            if isinstance(value, bool) or not isinstance(value, int):
                raise SettingsError(f"{name} must be an integer")
        elif name in FLOAT_BOUNDS:
            low, high = FLOAT_BOUNDS[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SettingsError(f"{name} must be a number")
            value = float(value)
            if not math.isfinite(value):
                raise SettingsError(f"{name} must be finite")
        elif name in TEXT_PATTERNS:
            pattern, description = TEXT_PATTERNS[name]
            if not isinstance(value, str) or not pattern.match(value):
                raise SettingsError(f"{name}={value!r} is not {description}")
            values[name] = value
            continue
        elif name == "metricx_files_sha256":
            values[name] = _pins(value)
            continue
        else:                                            # pragma: no cover - a new kind
            raise SettingsError(f"{name} has no check")
        if not low <= value <= high:
            raise SettingsError(f"{name}={value} is outside [{low}, {high}]")
        values[name] = value
    if values["gate_min_length_ratio"] >= values["gate_max_length_ratio"]:
        raise SettingsError("gate_min_length_ratio must be below gate_max_length_ratio")
    _check_metricx_room(values)
    return values


def _defaults() -> dict[str, object]:
    return {name: _copy(value) for name, value in DEFAULTS.items()}


def _without(doc: dict, names: tuple[str, ...]) -> dict:
    return {k: v for k, v in doc.items() if k not in names}


def _pins(value: object) -> dict[str, str]:
    """``metricx_files_sha256``: file name -> lowercase hex SHA-256."""
    if not isinstance(value, dict):
        raise SettingsError("metricx_files_sha256 must map file names to SHA-256 digests")
    if len(value) > MAX_PINNED_FILES:
        raise SettingsError(f"metricx_files_sha256 pins more than {MAX_PINNED_FILES} files")
    for name, digest in value.items():
        if not isinstance(name, str) or not _FILE_NAME.match(name):
            raise SettingsError(f"metricx_files_sha256: {name!r} is not a file name")
        if not isinstance(digest, str) or not _HEX64.match(digest):
            raise SettingsError(f"metricx_files_sha256: {name} needs 64 lowercase hex digits")
    if value and "model.safetensors" not in value:
        raise SettingsError("metricx_files_sha256 must pin model.safetensors")
    return dict(sorted(value.items()))


def metricx_room(max_translation_bytes: int) -> int:
    """The MetricX input tokens a translation limit needs.

    MetricX reads ``candidate: <hyp> reference: <ref>`` and cuts what is past
    its input length off the end, which is the reference: a translation long
    enough in tokens would push the reference out, and MetricX would score it
    blind. So the input must hold the longest translation at its worst (text
    chosen to tokenise badly stays under one token per byte; measured: 0.77)
    and a reference as long (English: about 0.3 tokens per byte, counted here
    as 0.5), with 16 tokens for the words around them.
    """
    return max_translation_bytes + (max_translation_bytes + 1) // 2 + 16


def _check_metricx_room(doc: dict) -> None:
    need = metricx_room(doc["max_translation_bytes"])
    if need > doc["metricx_max_input_tokens"]:
        raise SettingsError(
            f"max_translation_bytes={doc['max_translation_bytes']} needs "
            f"metricx_max_input_tokens of at least {need} (it is "
            f"{doc['metricx_max_input_tokens']}): a longer translation could push the reference "
            "out of what MetricX reads")


def _check_cross_fields(doc: dict) -> None:
    """Rules that tie two fields together."""
    _check_metricx_room(doc)
    room = doc["eval_data_delay_seconds"] - doc["eval_decision_margin_seconds"]
    if doc["complete_grace_seconds"] > room:
        raise SettingsError(
            f"complete_grace_seconds={doc['complete_grace_seconds']} is more than "
            f"eval_data_delay_seconds - eval_decision_margin_seconds ({room}): the API would "
            "release a round's evaluation data before its last uploads are checked")
    if doc["gate_min_length_ratio"] >= doc["gate_max_length_ratio"]:
        raise SettingsError(
            f"gate_min_length_ratio={doc['gate_min_length_ratio']} must be below "
            f"gate_max_length_ratio ({doc['gate_max_length_ratio']})")
