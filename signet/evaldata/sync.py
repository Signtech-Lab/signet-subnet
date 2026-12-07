"""The validator's side of a round's data: watch, sync the models, fetch the clips.

Three things, all against the owner's API and all signed by the validator's
hotkey (the API serves models and clips only to hotkeys on the owner's
validator whitelist, and answers anyone else ``403 not_whitelisted``):

* **Watch.** While a round runs, ``/rounds/current`` publishes the hash of the
  round's evaluation data. The validator writes down the first value it sees
  for each round. That record is the validator's own, not the API's: if the
  API later released data with another hash, the selection was changed behind
  the round's back, and the validator refuses it. The owner may draw a round's
  data again while the round is open; the API then publishes the replaced hash
  beside the new one (``eval_commitment_replaced``), and a validator that sees
  this before the round closes takes the new hash. After the close nothing
  about a round's data can change.
* **Models.** From the completion deadline, the round's accepted models: each
  receipt's signature is checked against the API's hotkey and each file's
  sha256 against its receipt. With them, the settings the round is scored with
  (time limit, gates, tie margin, burn rate...), signed by the API's hotkey for
  this round and checked against the settings bounds. And the round's past
  winners (``signet.evaldata.decision``), signed by the API's hotkey: the one
  list every validator rules resubmitted winners out against. And the owner's
  coldkey blacklist as of the moment the models became final
  (``signet.evaldata.blacklist``), signed likewise: the models every validator
  leaves unevaluated.
* **Clips.** From the release (close + the sync period), the bundle: the
  release record's signature is checked, the bundle's manifest against the
  commitment, every clip against the manifest, and the whole file against the
  record. Then the clips are unpacked for scoring.

Nothing here is ever published. The clips and their English are the round's
private evaluation data: keep ``state/`` out of anything public.

Layout, under ``<state>/rounds/<round>/``:

    submissions.json             the accepted models, with their receipts
    settings.json                the round's scoring settings, signed by the API
    past_winners.json            earlier rounds' winners, signed by the API
    blacklist.json               the coldkeys barred from the round, signed by the API
    models/<hotkey>.safetensors  each model, verified
    bundle.tar                   the bundle, verified
    release.json                 the signed release record
    eval/manifest.json           the clips' order, hashes and English
    eval/clips/0000.mp4 ...      the clips, verified again as written
    status.json                  what is done, or that the round is void
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from signet.common import http
from signet.common.hashing import canonical_json
from signet.evaldata.bundle import (
    EvalFormatError,
    Manifest,
    check_release,
    path_validator_bundle,
    path_validator_submissions,
    unpack,
    verify_bundle,
    verify_release,
)
from signet.submission import protocol as P
from signet.submission.client import ApiClient, ApiError

log = logging.getLogger(__name__)

#: Statuses the API answers while the data is simply not there yet.
_NOT_YET = {425, 503}

Download = Callable[..., int]


class ValidatorApi(ApiClient):
    """The validator routes of the owner's API."""

    def validator_submissions(self, round_id: int) -> dict:
        return self._signed("GET", path_validator_submissions(round_id))

    def validator_eval_bundle(self, round_id: int) -> dict:
        return self._signed("GET", path_validator_bundle(round_id))

    def publish_result(self, round_id: int, summary: dict) -> dict:
        """Post this validator's summary of a round (reference validators only)."""
        from signet.evaldata.decision import path_validator_result

        return self._signed("POST", path_validator_result(round_id), canonical_json(summary))

    def latest_decision(self) -> dict:
        from signet.evaldata.decision import PATH_VALIDATOR_DECISION_LATEST

        return self._signed("GET", PATH_VALIDATOR_DECISION_LATEST)

    def round_decision(self, round_id: int) -> dict:
        from signet.evaldata.decision import path_validator_decision

        return self._signed("GET", path_validator_decision(round_id))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------- watch


class CommitmentLog:
    """Each round's commitment as this validator saw it published.

    A commitment says a round's evaluation data was fixed without seeing the
    models. The owner may draw a round's data again while the round is still
    open; the API then publishes the new commitment together with the ones it
    replaced. This validator goes along with that only if it sees the change
    itself before the round closes, and the API lists the commitment it had
    seen as replaced. A change it first sees after the close, or one the API
    does not own up to, is refused as before: the round's data will not match
    what was written down here.
    """

    def __init__(self, path: Path):
        self.path = path

    def _load(self) -> dict:
        if not self.path.is_file():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def get(self, round_id: int) -> dict | None:
        return self._load().get(str(round_id))

    def record(self, round_id: int, commitment: str, *, seen_at: str,
               replaced: tuple[str, ...] = (), still_open: bool = False) -> None:
        """Write down the first sighting. If the published value changes: accept
        it when the round is still open and the API lists what was seen here as
        replaced; shout otherwise."""
        seen = self._load()
        first = seen.get(str(round_id))
        if first is None:
            seen[str(round_id)] = {"commitment": commitment, "first_seen": seen_at}
            _write_json(self.path, seen)
            log.info("round %s: evaluation data committed as %s", round_id, commitment)
        elif first["commitment"] != commitment:
            if still_open and first["commitment"] in replaced:
                history = [*first.get("replaced", []),
                           {"commitment": first["commitment"], "first_seen": first["first_seen"],
                            "replaced_seen": seen_at}]
                seen[str(round_id)] = {"commitment": commitment, "first_seen": seen_at,
                                       "replaced": history}
                _write_json(self.path, seen)
                log.warning("round %s: the owner replaced the evaluation data's commitment %s "
                            "(seen %s) with %s while the round was open; this round is now "
                            "checked against the new one", round_id, first["commitment"],
                            first["first_seen"], commitment)
                return
            log.error("round %s: the API now publishes commitment %s, but %s was published "
                      "at %s; this round's evaluation data will be refused",
                      round_id, commitment, first["commitment"], first["first_seen"])


def _open_now(current: dict) -> bool:
    """Whether the round the API calls current is still open by this machine's clock."""
    try:
        closes = datetime.fromisoformat(str(current["closes_at"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return False
    if closes.tzinfo is None:
        closes = closes.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) < closes


def observe(api: ApiClient, commitments: CommitmentLog) -> dict:
    """Record the open round's published commitment, if there is one yet."""
    current = api.round_current()
    commitment = current.get("eval_commitment")
    if commitment:
        listed = current.get("eval_commitment_replaced")
        replaced = tuple(entry["commitment"] for entry in listed
                         if isinstance(entry, dict) and isinstance(entry.get("commitment"), str)) \
            if isinstance(listed, list) else ()
        commitments.record(int(current["round_id"]), commitment,
                           seen_at=current.get("now") or _now(), replaced=replaced,
                           still_open=_open_now(current))
    return current


@dataclass
class RoundFiles:
    root: Path
    round_id: int

    @property
    def dir(self) -> Path:
        return self.root / "rounds" / f"{self.round_id:06d}"

    @property
    def status_path(self) -> Path:
        return self.dir / "status.json"

    def status(self) -> dict:
        if not self.status_path.is_file():
            return {}
        return json.loads(self.status_path.read_text(encoding="utf-8"))

    def update(self, **changes) -> dict:
        status = {**self.status(), **changes}
        _write_json(self.status_path, status)
        return status

    def model_path(self, hotkey: str) -> Path:
        return self.dir / "models" / f"{hotkey}.safetensors"


def fetch_models(api: ValidatorApi, files: RoundFiles, *, download: Download = http.download
                 ) -> list[dict]:
    """Download and verify every accepted model of the round. Returns their records."""
    answer = api.validator_submissions(files.round_id)
    signer = api.api_hotkey
    if answer.get("receipt_signer") != signer:
        raise EvalFormatError(f"receipts are signed by {answer.get('receipt_signer')}, "
                              f"not the API hotkey {signer}")
    settings = check_round_settings(answer.get("settings"), files.round_id, signer)
    from signet.evaldata.blacklist import BlacklistError, check_blacklist
    from signet.evaldata.decision import DecisionError, check_past_winners

    try:
        past = check_past_winners(answer.get("past_winners"), files.round_id, signer)
        barred = check_blacklist(answer.get("blacklist"), files.round_id, signer)
    except (DecisionError, BlacklistError) as exc:
        raise EvalFormatError(str(exc)) from None
    kept = []
    for sub in answer["submissions"]:
        receipt = sub.get("receipt") or {}
        body = receipt.get("body") or {}
        if not P.verify_receipt(body, receipt.get("signature", ""), signer):
            raise EvalFormatError(f"{sub.get('hotkey')}: the receipt is not signed by {signer}")
        if body.get("status") != P.ACCEPTED or body.get("round_id") != files.round_id \
                or body.get("hotkey") != sub.get("hotkey") \
                or body.get("weights_sha256") != sub.get("weights_sha256"):
            raise EvalFormatError(f"{sub.get('hotkey')}: the listing does not match its receipt")
        target = files.model_path(body["hotkey"])
        if not (target.is_file() and _sha256(target) == body["weights_sha256"]):
            download(sub["weights_url"], target, max_bytes=body["size_bytes"])
            if _sha256(target) != body["weights_sha256"]:
                target.unlink(missing_ok=True)
                raise EvalFormatError(f"{body['hotkey']}: the downloaded model does not match "
                                      "its receipt")
        kept.append({key: value for key, value in sub.items() if key != "weights_url"})
    _write_json(files.dir / "settings.json", settings)
    _write_json(files.dir / "past_winners.json", {
        "round_id": files.round_id, "as_of": past["as_of"], "winners": past["winners"],
        "signed": {**answer["past_winners"], "signer": signer}})
    _write_json(files.dir / "blacklist.json", {
        "round_id": files.round_id, "as_of": barred["as_of"], "coldkeys": barred["coldkeys"],
        "signed": {**answer["blacklist"], "signer": signer}})
    _write_json(files.dir / "submissions.json", {"round_id": files.round_id, "submissions": kept})
    log.info("round %s: %s model(s) synced", files.round_id, len(kept))
    return kept


def check_round_settings(signed: object, round_id: int, signer: str) -> dict:
    """The round's settings record, verified; what sync writes to settings.json."""
    from signet.evaluation.policy import ScoringPolicy
    from signet.submission.settings import SettingsError, SubmissionSettings

    if not isinstance(signed, dict) or not isinstance(signed.get("body"), dict):
        raise EvalFormatError(f"round {round_id}: the API sent no signed settings; "
                              "upgrade signet or wait for the API to be upgraded")
    body = signed["body"]
    if not P.verify_round_settings(body, signed.get("signature", ""), signer):
        raise EvalFormatError(f"round {round_id}: the settings are not signed by {signer}")
    if body.get("round_id") != round_id:
        raise EvalFormatError(f"the settings are round {body.get('round_id')}'s, not {round_id}'s")
    try:
        settings = SubmissionSettings.from_dict(body.get("settings"))
        ScoringPolicy.from_dict(settings.scoring())
    except SettingsError as exc:
        raise EvalFormatError(f"round {round_id}: the signed settings are invalid: {exc}") from None
    return {"round_id": round_id, "version": body.get("version"),
            "effective_from": body.get("effective_from"), "settings": settings.to_dict(),
            "signed": {"body": body, "signature": signed["signature"], "signer": signer}}


def fetch_bundle(api: ValidatorApi, files: RoundFiles, *, commitments: CommitmentLog | None = None,
                 download: Download = http.download) -> Manifest:
    """Download, verify and unpack the round's evaluation data. Returns its manifest."""
    answer = api.validator_eval_bundle(files.round_id)
    record = check_release(answer.get("release"))
    signer = api.api_hotkey
    if record["round_id"] != files.round_id:
        raise EvalFormatError(f"asked for round {files.round_id}, released {record['round_id']}")
    if answer.get("signer") != signer or not verify_release(record, answer.get("signature"), signer):
        raise EvalFormatError(f"the release record is not signed by the API hotkey {signer}")
    seen = commitments.get(files.round_id) if commitments is not None else None
    if seen is not None and seen["commitment"] != record["commitment"]:
        raise EvalFormatError(
            f"the API published commitment {seen['commitment']} during round {files.round_id} "
            f"(first seen {seen['first_seen']}) but released {record['commitment']}: the "
            "evaluation data was changed after models arrived")
    bundle = files.dir / "bundle.tar"
    download(answer["url"], bundle, max_bytes=record["bundle_bytes"])
    try:
        manifest = verify_bundle(bundle, commitment=record["commitment"], round_id=files.round_id,
                                 clip_count=record["clip_count"],
                                 bundle_sha256=record["bundle_sha256"])
    except EvalFormatError:
        bundle.unlink(missing_ok=True)
        raise
    unpack(bundle, manifest, files.dir / "eval")
    _write_json(files.dir / "release.json", {
        "release": record, "signature": answer["signature"], "signer": signer,
        "commitment_seen": seen})
    log.info("round %s: %s clips verified%s", files.round_id, manifest.clip_count,
             "" if seen else " (no commitment was seen during the round)")
    return manifest


# --------------------------------------------------------------------- the loop


@dataclass
class Sync:
    api: ValidatorApi
    state: Path
    download: Download = http.download

    @property
    def commitments(self) -> CommitmentLog:
        return CommitmentLog(self.state / "eval-commitments.json")

    def fetch_round(self, round_id: int) -> dict:
        """Whatever is due for one round. Returns its status; safe to repeat."""
        files = RoundFiles(self.state, round_id)
        status = files.status()
        if status.get("void"):
            return status
        if not status.get("models"):
            try:
                fetch_models(self.api, files, download=self.download)
                status = files.update(models=_now())
            except ApiError as exc:
                if exc.status not in _NOT_YET:
                    raise
                log.debug("round %s models: %s", round_id, exc.code)
        if not status.get("eval"):
            try:
                fetch_bundle(self.api, files, commitments=self.commitments, download=self.download)
                status = files.update(eval=_now())
            except ApiError as exc:
                if exc.status == 410:
                    log.warning("round %s is void: %s", round_id, exc.detail)
                    return files.update(void=True, detail=exc.detail)
                if exc.status not in _NOT_YET:
                    raise
                log.debug("round %s evaluation data: %s", round_id, exc.code)
        return status

    def tick(self) -> None:
        current = observe(self.api, self.commitments)
        closed = int(current["round_id"]) - 1
        if closed >= 1:
            self.fetch_round(closed)

    def run(self, *, poll_seconds: int = 60, sleep=time.sleep,
            stop: Callable[[], bool] = lambda: False) -> None:
        while not stop():
            try:
                self.tick()
            except (ApiError, EvalFormatError, http.FetchError, OSError) as exc:
                log.warning("sync: %s: %s", type(exc).__name__, exc)
            sleep(poll_seconds)
