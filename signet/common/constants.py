"""Protocol constants: the defaults of the owner's settings.

Almost every value here is only the starting value of a field of the owner's
settings document (``signet.submission.settings``). The owner changes them on
the dashboard's owner page; each round is scored, and its evaluation data
prepared, with the version the API froze and signed for that round.

What is not a setting, and why:

* ``ROUND_SECONDS``: rounds are 24 hours numbered from the genesis, so a
  different length would renumber every round.
* ``FEATURE_FILES_SHA256``: the feature extractors are part of the
  architecture. Their source files are pinned in ``signet.features.assets``;
  other pins would only make every validator refuse to extract.
* The clip-score formula itself.
"""

from __future__ import annotations

from typing import Final

#: Round length: one day of submissions, scored together.
ROUND_SECONDS: Final[int] = 24 * 60 * 60

# ---------------------------------------------------------------------------
# Round evaluation and scoring (signet.evaluation)
# ---------------------------------------------------------------------------
#
# How a validator turns one round's synced models and clips into one winner.
# Every model is weights for an owner-fixed architecture, run by the network's
# own inference code, so what varies between models is only what they output.
#
# Per clip, from the model's English (hyp) and the reference (ref):
#
#     q = SCORE_W_METRICX * 4 * (25 - MetricX-24) + SCORE_W_CHRF * chrF     (0..100)
#
# or 0 when the output fails a clip gate (empty, too short, too long, a looped
# phrase, MetricX's own input labels) or is not grounded: it must score higher
# against its own reference than against each of GROUNDING_DISTRACTORS other
# references of the round. A model's score is the mean q over the round's clips. The highest
# score among valid models wins; scores within TIE_EPSILON of the top go to the
# earliest receipt. The winner gets 1 - BURN_RATE of the miner weight and
# BURN_UID gets the rest.
#
# Every tunable value below is the DEFAULT of a field of the owner's settings
# document (signet.submission.settings), named in lower case (BURN_RATE ->
# burn_rate). The owner changes them on the dashboard's owner page; validators
# score each round with the values the API signs for that round.

#: Wall-clock limit per model, in seconds: loading its weights plus translating
#: every clip of the round. A model still running at the limit is out of the
#: round. Metric scoring happens afterwards and is not counted.
EVAL_TIME_LIMIT_SECONDS: Final[int] = 120

#: Longest translation kept, in UTF-8 bytes. The architecture's decoder stops
#: here, which is what bounds how long any model can take; anything longer is
#: cut to this before scoring.
MAX_TRANSLATION_BYTES: Final[int] = 384

#: Weights of the two metrics in a clip's score. MetricX-24 (0 best, 25 worst)
#: is mapped to 0..100 as 4 * (25 - MetricX); chrF is already 0..100.
SCORE_W_METRICX: Final[float] = 0.70
SCORE_W_CHRF: Final[float] = 0.30

#: chrF's parameters: sacreBLEU's documented defaults (character 6-grams, no
#: word n-grams, recall weighted twice as heavily as precision), stated so a
#: library upgrade cannot move every score.
CHRF_CHAR_ORDER: Final[int] = 6
CHRF_WORD_ORDER: Final[int] = 0
CHRF_BETA: Final[int] = 2

#: Decimal places MetricX and chrF are rounded to per clip, before the clip
#: score is computed, and that a model's mean score is rounded to. Two GPUs can
#: differ in a learned metric's last bits; rounding turns that into agreement.
CLIP_METRIC_DECIMALS: Final[int] = 2
MODEL_SCORE_DECIMALS: Final[int] = 2

#: MetricX-24 hybrid, run on (hyp, ref) with an empty source: sign video has no
#: source text. Google publishes it as pickle files only, so each validator
#: converts it once (``signet validator metricx``) and the result is pinned here.
METRICX_CHECKPOINT: Final[str] = "google/metricx-24-hybrid-xxl-v2p6-bfloat16"
METRICX_TOKENIZER: Final[str] = "google/mt5-xxl"
METRICX_MAX_INPUT_TOKENS: Final[int] = 1536

#: File name -> SHA-256 of every file ``signet validator metricx`` writes
#: (weights, config and tokenizer). Empty until the owner pins it on the
#: dashboard (``metricx_files_sha256``); validators refuse to score with an
#: unpinned MetricX or with any file not listed.
METRICX_FILES_SHA256: Final[dict[str, str]] = {}

#: Clip gates, on whitespace-separated words. An output with fewer than
#: MIN_RATIO * ref words, or more than MAX_RATIO * ref words + SLACK, scores 0.
GATE_MIN_LENGTH_RATIO: Final[float] = 0.3
GATE_MAX_LENGTH_RATIO: Final[float] = 3.0
GATE_MAX_LENGTH_SLACK_WORDS: Final[int] = 5

#: Clip gate: an output in which one word n-gram of this size appears
#: GATE_REPEAT_LIMIT times or more (case-insensitive) scores 0.
GATE_REPEAT_NGRAM: Final[int] = 3
GATE_REPEAT_LIMIT: Final[int] = 3

#: Clip gate against outputs that are not translations of their clip: the
#: output's q against its own reference must beat its q against each of this
#: many other references of the round (the next clips in the round's order with
#: a different reference). A fluent generic sentence ("in this video I will show
#: you how to do it") scores well against many references through MetricX's
#: fluency judgement; it scores about as well against the distractors, so it
#: fails this gate on about k/(k+1) of clips. 0 turns the gate off. Each
#: distractor is one more MetricX pair per clip.
GROUNDING_DISTRACTORS: Final[int] = 3

#: Model gate: the same translation (after normalising whitespace and case) on
#: this many of the round's clips or more puts the model out of the round. Empty
#: outputs count as the same translation.
SAME_OUTPUT_LIMIT: Final[int] = 5

#: File name -> SHA-256 of every feature-extractor file `signet validator
#: extractors` writes (MediaPipe landmarkers; DINOv2 face and hand backbones
#: converted from SHuBERT's checkpoints). Feature extraction refuses any other
#: files: validators extracting with different files would score different inputs.
FEATURE_FILES_SHA256: Final[dict[str, str]] = {
    "pose_landmarker_full.task": "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1",
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "dinov2_face.safetensors": "5356c2c1da10d5693031123dca1938d1115360a11a0037ef0d4dc0cc1d50f1ea",
    "dinov2_hand.safetensors": "9aa21c72e32ff203f5f75855b4a15f9d3329839e8c663bb66b739beb91918f43",
}

#: Weights checks, on every value read as float32: a model with any value
#: whose magnitude exceeds this, or any subnormal value, is out before it runs.
#: The starting weights' largest magnitude is about 35. Values far beyond any
#: trained model's, and subnormals (which GPUs may flush to zero or not), exist
#: only to make outputs depend on one GPU's summation order.
MAX_ABS_WEIGHT: Final[float] = 1.0e4

#: The Unicode version cleaning and the gates are computed with
#: (``unicodedata.unidata_version``). NFKC and character categories change
#: between versions, and a model writes raw bytes, so it can emit a character
#: two Python versions clean differently. Validators on any other version
#: abstain. 15.0.0 is Python 3.12's.
UNICODE_VERSION: Final[str] = "15.0.0"

#: A valid model must score above this to be paid.
MIN_WINNING_SCORE: Final[float] = 0.0

#: Default winning-score ceiling: 100.0 is no ceiling (a score is 0-100). A
#: validator may set a lower one privately in its ``SIGNET_MAX_WINNING_SCORE``
#: environment variable (see signet.evaluation.round); a valid model scoring
#: above it cannot win, so a score too high to be honest translation (the mark
#: of one that memorised the public evaluation corpus) does not take the round.
#: The active value is never put in the signed settings, the API or the chain.
MAX_WINNING_SCORE: Final[float] = 100.0

#: Scores within this of the best count as tied; the earliest receipt among
#: them wins. It absorbs hardware drift in the metrics, not sampling noise.
TIE_EPSILON: Final[float] = 0.05

#: The owner's UID, and the share of miner weight it gets every round. The
#: winner gets the rest; with no valid model, BURN_UID gets all of it.
#: Validators set no weights with a burn UID that is not the subnet owner's on
#: chain, whatever the settings say.
BURN_UID: Final[int] = 0
BURN_RATE: Final[float] = 0.0


# ---------------------------------------------------------------------------
# Evaluation data timeline (defaults of the owner's settings)
# ---------------------------------------------------------------------------
#
# When a round's evaluation data moves. The owner job and the API read the
# version frozen for each round; validators see the same values in the round's
# signed settings.

#: Uploads for a round open only once its commitment is on record.
EVAL_REQUIRE_COMMITMENT: Final[bool] = True

#: The owner job commits a round this long before it opens.
EVAL_PREPARE_LEAD_SECONDS: Final[int] = 15 * 60

#: From submission close to the release of the evaluation data: the period in
#: which validators sync the round's models.
EVAL_DATA_DELAY_SECONDS: Final[int] = 2 * 60 * 60

#: Time the API keeps, after uploads may no longer complete, to check the last
#: of them before the release. complete_grace_seconds may not exceed
#: EVAL_DATA_DELAY_SECONDS minus this.
EVAL_DECISION_MARGIN_SECONDS: Final[int] = 15 * 60

#: The round is void if its bundle is still missing this long after release.
EVAL_VOID_AFTER_SECONDS: Final[int] = 6 * 60 * 60

#: Largest bundle the API accepts, and the lifetime of the owner's upload
#: credential and of validators' download links.
EVAL_MAX_BUNDLE_BYTES: Final[int] = 4 << 30
EVAL_UPLOAD_TTL_SECONDS: Final[int] = 60 * 60
EVAL_DOWNLOAD_TTL_SECONDS: Final[int] = 60 * 60


def _validate() -> None:
    """Fail at import on an inconsistent edit, before any round is scored with it."""
    score = SCORE_W_METRICX + SCORE_W_CHRF
    if abs(score - 1.0) > 1e-9 or min(SCORE_W_METRICX, SCORE_W_CHRF) < 0:
        raise ValueError(f"clip score weights must be >= 0 and sum to 1.0, got {score}")
    if not 0.0 <= BURN_RATE <= 1.0:
        raise ValueError(f"BURN_RATE must be within [0, 1], got {BURN_RATE}")
    if BURN_UID < 0:
        raise ValueError(f"BURN_UID must be a uid, got {BURN_UID}")
    if EVAL_TIME_LIMIT_SECONDS <= 0:
        raise ValueError(f"EVAL_TIME_LIMIT_SECONDS must be positive, got {EVAL_TIME_LIMIT_SECONDS}")
    if MAX_TRANSLATION_BYTES < 1:
        raise ValueError(f"MAX_TRANSLATION_BYTES must be positive, got {MAX_TRANSLATION_BYTES}")
    if not 0 <= GATE_MIN_LENGTH_RATIO < GATE_MAX_LENGTH_RATIO:
        raise ValueError("the clip length band must have 0 <= minimum < maximum")
    if GROUNDING_DISTRACTORS < 0 or MAX_ABS_WEIGHT <= 0:
        raise ValueError("GROUNDING_DISTRACTORS and MAX_ABS_WEIGHT out of range")
    if GATE_REPEAT_NGRAM < 1 or GATE_REPEAT_LIMIT < 2 or SAME_OUTPUT_LIMIT < 2:
        raise ValueError("repetition limits must allow at least one occurrence")
    if TIE_EPSILON < 0 or CLIP_METRIC_DECIMALS < 0 or MODEL_SCORE_DECIMALS < 0:
        raise ValueError("TIE_EPSILON and the decimal places must not be negative")
    for name, digest in [*((f"METRICX_FILES_SHA256[{k!r}]", v) for k, v in METRICX_FILES_SHA256.items()),
                         *((f"FEATURE_FILES_SHA256[{k!r}]", v) for k, v in FEATURE_FILES_SHA256.items())]:
        if not _is_hex_sha256(digest):
            raise ValueError(f"{name} must be 64 lowercase hex characters")


def _is_hex_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


_validate()
