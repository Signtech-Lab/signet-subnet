"""A round's decision, published for validators that copy weights.

Scoring a round needs a GPU, MetricX-24 and every model of the day. A validator
that does not want to run that can copy the decision of the owner's reference
validator instead. Two documents carry it:

* **Summary** (``signet-round-summary/1``). After scoring a round, the reference
  validator (``signet validator run --publish-results``) posts what it decided:
  the winner, the burn rate and burn UID, and each model's status and score.
  Never the translations: those are as private as the clips. The API accepts it
  only from the hotkeys it trusts (its reference validators, and whitelisted
  validators the owner allowed to publish), only for a round whose evaluation
  data was released, only with a winner among the round's accepted models and
  only with the burn rate and burn UID the round's frozen settings say.
* **Decision** (``signet-round-decision/1``). The summary as the API stored it,
  with a version (a republished round gets the next one) and the time it was
  published, signed by the API's hotkey. ``signet validator copy`` fetches the
  newest one, checks the signature against the API hotkey it was given, and
  sets the same weights a scoring validator would: the winner gets
  ``1 - burn_rate`` and ``burn_uid`` the rest. The copier sets nothing unless
  ``burn_uid`` is the subnet owner's UID on chain at that moment, a check in its
  own package, so the API cannot send the burn share anywhere else. A summary
  without ``burn_uid`` (published before it was a setting) means UID 0.

A void round (no evaluation data released) has no decision: weights stay on the
newest round that had one.

The decisions are also the network's record of past winners. With a round's
models the API sends a third document, **past winners**
(``signet-past-winners/1``): every earlier round's winner as its newest decision
published before the round's models became final said, with the winner's file
hash and content hash, signed by the API hotkey. Every validator rules out
resubmitted past winners against this one list, so validators that missed a
round, or scored one differently, still agree on who is a past winner.
"""

from __future__ import annotations

import hashlib
import math
import re

from signet.common import constants as C
from signet.common.hashing import canonical_json
from signet.evaldata.bundle import PREFIX

SUMMARY_FORMAT = "signet-round-summary/1"
DECISION_FORMAT = "signet-round-decision/1"
PAST_WINNERS_FORMAT = "signet-past-winners/1"

#: Longest reason kept per model; reasons are short codes plus a detail.
MAX_REASON_CHARS = 300
#: Most models one summary may list (one per hotkey, 256 UIDs).
MAX_MODELS = 1024

SCORED = "scored"
OUT = "out"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SUMMARY_KEYS = {"format", "round_id", "winner", "burn_rate", "spec_version", "result_sha256",
                 "models"}
#: Keys a summary may lack: published before they existed. ``summary_burn_uid``
#: reads the burn UID with its default.
_SUMMARY_OPTIONAL = {"burn_uid"}
_MODEL_KEYS = {"hotkey", "status", "reason", "score", "content_sha256"}
_DECISION_KEYS = {"format", "round_id", "version", "published_by", "published_at", "summary"}
_PAST_KEYS = {"format", "round_id", "as_of", "winners"}
_WINNER_KEYS = {"round_id", "hotkey", "weights_sha256", "content_sha256"}


class DecisionError(ValueError):
    """A summary or decision that is not exactly what it should be."""


# --------------------------------------------------------------------- paths


def path_validator_result(round_id: int) -> str:
    """POST: the reference validator publishes its summary of a round."""
    return f"{PREFIX}/validator/rounds/{round_id}/result"


def path_validator_decision(round_id: int) -> str:
    """GET: one round's newest decision, signed."""
    return f"{PREFIX}/validator/rounds/{round_id}/decision"


PATH_VALIDATOR_DECISION_LATEST = f"{PREFIX}/validator/decisions/latest"


# --------------------------------------------------------------------- summary


def summary_from_result(doc: dict, result_bytes: bytes) -> dict:
    """The publishable summary of one ``result.json`` (its parsed ``doc`` and its bytes)."""
    if doc.get("void"):
        raise DecisionError(f"round {doc.get('round_id')} is void; there is nothing to publish")
    models = []
    for model in doc.get("models", []):
        score = model.get("score")
        models.append({"hotkey": model["hotkey"], "status": model["status"],
                       "reason": (model.get("reason") or "")[:MAX_REASON_CHARS],
                       "score": None if score is None else float(score),
                       "content_sha256": model.get("content_sha256")})
    return check_summary({
        "format": SUMMARY_FORMAT,
        "round_id": doc["round_id"],
        "winner": doc.get("winner"),
        "burn_rate": float(doc["burn_rate"]),
        "burn_uid": int(doc.get("burn_uid", C.BURN_UID)),
        "spec_version": int((doc.get("rules") or {}).get("spec_version", 0)),
        "result_sha256": hashlib.sha256(result_bytes).hexdigest(),
        "models": models,
    })


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _hotkey(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 64


def check_summary(doc: object) -> dict:
    """``doc`` if it is a well-formed summary; DecisionError otherwise."""
    if not isinstance(doc, dict) or not _SUMMARY_KEYS <= set(doc) <= _SUMMARY_KEYS | _SUMMARY_OPTIONAL:
        raise DecisionError(f"a summary has the keys {sorted(_SUMMARY_KEYS)} "
                            f"and optionally {sorted(_SUMMARY_OPTIONAL)}")
    if doc["format"] != SUMMARY_FORMAT:
        raise DecisionError(f"summary format must be {SUMMARY_FORMAT!r}")
    round_id = doc["round_id"]
    if not isinstance(round_id, int) or isinstance(round_id, bool) or round_id < 1:
        raise DecisionError("round_id must be a positive integer")
    if not _number(doc["burn_rate"]) or not 0.0 <= doc["burn_rate"] <= 1.0:
        raise DecisionError("burn_rate must be a number within [0, 1]")
    burn_uid = doc.get("burn_uid", C.BURN_UID)
    if not isinstance(burn_uid, int) or isinstance(burn_uid, bool) or not 0 <= burn_uid <= 65535:
        raise DecisionError("burn_uid must be a uid")
    if not isinstance(doc["spec_version"], int) or isinstance(doc["spec_version"], bool):
        raise DecisionError("spec_version must be an integer")
    if not isinstance(doc["result_sha256"], str) or not _HEX64.match(doc["result_sha256"]):
        raise DecisionError("result_sha256 must be 64 lowercase hex digits")
    models = doc["models"]
    if not isinstance(models, list) or len(models) > MAX_MODELS:
        raise DecisionError(f"models must be a list of at most {MAX_MODELS}")
    seen: dict[str, str] = {}
    for model in models:
        if not isinstance(model, dict) or set(model) != _MODEL_KEYS:
            raise DecisionError(f"each model has exactly the keys {sorted(_MODEL_KEYS)}")
        if not _hotkey(model["hotkey"]) or model["hotkey"] in seen:
            raise DecisionError("each model needs a distinct hotkey")
        if model["status"] not in (SCORED, OUT):
            raise DecisionError(f"a model's status is {SCORED!r} or {OUT!r}")
        if not isinstance(model["reason"], str) or len(model["reason"]) > MAX_REASON_CHARS:
            raise DecisionError(f"a reason is a string of at most {MAX_REASON_CHARS} characters")
        score = model["score"]
        if score is not None and not (_number(score) and 0.0 <= score <= 100.0):
            raise DecisionError("a score is null or a number within [0, 100]")
        if model["status"] == OUT and score is not None:
            raise DecisionError("a model that is out has no score")
        if not _optional_hex(model["content_sha256"]):
            raise DecisionError("content_sha256 is null or 64 lowercase hex digits")
        seen[model["hotkey"]] = model["status"]
    winner = doc["winner"]
    if winner is not None and (not _hotkey(winner) or seen.get(winner) != SCORED):
        raise DecisionError("the winner must be one of the summary's scored models")
    return doc


def summary_burn_uid(summary: dict) -> int:
    """The burn UID a checked summary names (UID 0 for one published before it did)."""
    return int(summary.get("burn_uid", C.BURN_UID))


def _optional_hex(value: object) -> bool:
    return value is None or (isinstance(value, str) and bool(_HEX64.match(value)))


# --------------------------------------------------------------------- decision


def decision_message(body: dict) -> bytes:
    """The exact bytes a decision signature covers."""
    if not isinstance(body, dict) or body.get("format") != DECISION_FORMAT:
        raise DecisionError(f"decision format must be {DECISION_FORMAT!r}")
    return canonical_json(body)


def sign_decision(body: dict, keypair) -> str:
    return "0x" + bytes(keypair.sign(decision_message(body))).hex()


def verify_decision(body: dict, signature: str, signer_ss58: str) -> bool:
    """Whether ``signature`` is ``signer_ss58``'s signature over ``body``."""
    from signet.common.chain import verify_signature

    if not isinstance(signature, str) or not signature.startswith("0x"):
        return False
    try:
        return verify_signature(signer_ss58, decision_message(body), bytes.fromhex(signature[2:]))
    except (ValueError, DecisionError):
        return False


def check_decision(doc: object, api_hotkey: str) -> dict:
    """The decision body from a ``{"decision", "signature"}`` response, verified.

    ``api_hotkey`` must come from the operator, never from the response.
    """
    if not isinstance(doc, dict) or not isinstance(doc.get("decision"), dict):
        raise DecisionError("the response holds no decision")
    body = doc["decision"]
    if set(body) != _DECISION_KEYS:
        raise DecisionError(f"a decision has exactly the keys {sorted(_DECISION_KEYS)}")
    if not verify_decision(body, doc.get("signature"), api_hotkey):
        raise DecisionError(f"the decision is not signed by the API hotkey {api_hotkey}")
    summary = check_summary(body["summary"])
    version = body["version"]
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise DecisionError("version must be a positive integer")
    if body["round_id"] != summary["round_id"]:
        raise DecisionError("the decision and its summary name different rounds")
    return body


# --------------------------------------------------------------------- past winners


def past_winners_message(body: dict) -> bytes:
    """The exact bytes a past-winners signature covers."""
    if not isinstance(body, dict) or body.get("format") != PAST_WINNERS_FORMAT:
        raise DecisionError(f"past winners format must be {PAST_WINNERS_FORMAT!r}")
    return canonical_json(body)


def sign_past_winners(body: dict, keypair) -> str:
    return "0x" + bytes(keypair.sign(past_winners_message(body))).hex()


def check_past_winners(signed: object, round_id: int, signer_ss58: str) -> dict:
    """The past-winners body sent with round ``round_id``'s models, verified.

    ``signer_ss58`` is the API hotkey the operator configured.
    """
    from signet.common.chain import verify_signature

    if not isinstance(signed, dict) or not isinstance(signed.get("body"), dict):
        raise DecisionError(f"round {round_id}: the API sent no signed past winners")
    body, signature = signed["body"], signed.get("signature")
    if set(body) != _PAST_KEYS:
        raise DecisionError(f"past winners have exactly the keys {sorted(_PAST_KEYS)}")
    try:
        good = (isinstance(signature, str) and signature.startswith("0x") and verify_signature(
            signer_ss58, past_winners_message(body), bytes.fromhex(signature[2:])))
    except ValueError:
        good = False
    if not good:
        raise DecisionError(f"round {round_id}: the past winners are not signed by {signer_ss58}")
    if body["round_id"] != round_id:
        raise DecisionError(f"the past winners are round {body['round_id']}'s, not {round_id}'s")
    winners = body["winners"]
    if not isinstance(winners, list):
        raise DecisionError("winners must be a list")
    for item in winners:
        if not isinstance(item, dict) or set(item) != _WINNER_KEYS:
            raise DecisionError(f"each past winner has exactly the keys {sorted(_WINNER_KEYS)}")
        earlier = item["round_id"]
        if not isinstance(earlier, int) or isinstance(earlier, bool) or not 1 <= earlier < round_id:
            raise DecisionError("a past winner's round must be an earlier round")
        if not _hotkey(item["hotkey"]) or not _optional_hex(item["weights_sha256"]) \
                or item["weights_sha256"] is None or not _optional_hex(item["content_sha256"]):
            raise DecisionError("a past winner needs a hotkey, a weights_sha256 and an "
                                "optional content_sha256")
    return body
