"""Evaluating one synced round: every model, every clip, one winner.

Input is what ``signet validator sync`` left under ``<state>/rounds/<round>/``:
the accepted models with their signed receipts, the round's scoring settings
(signed by the API, ``settings.json``), and the verified clips with their
English. Output is ``result.json`` beside them. It holds the models'
translations, so it is as private as the clips: never publish it.

The order of work keeps the expensive steps for models that can still win:

1. **Weights.** Models from a coldkey on the owner's blacklist, duplicates
   within the round and a model identical to an earlier round's winner (the
   same file, or the same numbers in another file: the content hash), layout
   and non-finite values (``signet.evaluation.weights``), all on the CPU.
   Earlier winners and the blacklist come from the round's
   ``past_winners.json`` and ``blacklist.json``: the lists the API signs and
   sends with the round's models, the same for every validator.
2. **Inference.** The runtime first prepares the round's clips once (feature
   extraction), outside every time limit. Then each remaining model in receipt
   order, inside the round's ``eval_time_limit_seconds``
   (``signet.evaluation.inference``). Then the model gate on repeated outputs.
3. **Metrics.** MetricX is loaded once, after the last model has run and freed
   the GPU, and scores every distinct (output, reference) pair; chrF alongside.
   Each clip's output is also scored against a few other clips' references
   (``grounding_distractors``), and it scores 0 unless its own reference beats
   them all (``signet.evaluation.scores.distractors``).
4. **Winner** (``signet.evaluation.winner``).

A failure that is this validator's (the round is not synced, this Python's
Unicode version is not the round's ``unicode_version``, MetricX is not
the pinned files, this package's spec for an architecture is not the one the
API accepted models against, no runtime for an architecture, a
``ValidatorFault``, a disk error) raises ``EvaluationError``: abstain from the
round rather than score it differently from everyone else. MetricX's files are
checked before any model runs, so a validator that would abstain at the end
finds out at the start.
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import time
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from signet import __spec_version__
from signet.common import constants as C
from signet.evaldata.blacklist import BLACKLISTED
from signet.evaldata.bundle import EvalFormatError, Manifest
from signet.evaldata.sync import RoundFiles
from signet.evaluation import inference, scores, text, winner
from signet.evaluation.policy import SETTINGS_FILE, ScoringPolicy
from signet.submission.architecture import ArchitectureSpec, published_specs
from signet.submission.settings import SettingsError

log = logging.getLogger(__name__)

RESULT_FORMAT = "signet-round-result/1"
RESULT_FILE = "result.json"

SCORED = "scored"
OUT = "out"
DUPLICATE = "duplicate"
PAST_WINNER = "past_winner"


class EvaluationError(RuntimeError):
    """This validator cannot evaluate the round as the network does. Abstain."""


class PairScorer(Protocol):
    def score_pairs(self, pairs: Iterable[tuple[str, str]]) -> list[float]: ...


@dataclass
class ModelEntry:
    hotkey: str
    coldkey: str | None
    architecture: str
    weights_sha256: str
    completed_at: str | None
    spec_sha256: str | None = None
    content_sha256: str | None = None
    status: str = SCORED
    reason: str = ""
    copy_of: str | None = None
    seconds: float | None = None
    score: float | None = None
    clips: list[dict] = field(default_factory=list)

    def rule_out(self, reason: str, *, copy_of: str | None = None) -> None:
        self.status, self.reason, self.copy_of = OUT, reason, copy_of
        self.score = None

    @property
    def valid(self) -> bool:
        return self.status == SCORED


@dataclass(frozen=True)
class PastWinner:
    round_id: int
    hotkey: str
    weights_sha256: str
    content_sha256: str | None


@dataclass
class RoundResult:
    round_id: int
    void: bool
    winner: str | None
    entries: list[ModelEntry]
    evaluated_at: str
    seconds: float
    rules: dict
    burn_rate: float = 0.0
    burn_uid: int = C.BURN_UID

    def weights(self, uid_of: Mapping[str, int], *, owner_uid: int | None) -> dict[int, float] | None:
        """UID -> weight for this round; the burn UID takes what the winner does not.

        ``owner_uid`` is the subnet owner hotkey's UID on the current metagraph.
        The burn share goes to the round's ``burn_uid`` setting, and if that is
        not the owner's UID it would pay whichever neuron holds it, so that is
        refused whatever the settings say.

        None for a void round: no evaluation data was released, so nothing was
        decided, and the validator keeps the weights it already has.
        """
        if self.void:
            return None
        vector = winner.weight_vector(self.winner, uid_of, burn_rate=self.burn_rate,
                                      burn_uid=self.burn_uid)
        if self.burn_uid in vector and owner_uid != self.burn_uid:
            raise EvaluationError(f"the burn UID {self.burn_uid} is not the subnet owner's UID "
                                  f"({owner_uid}); refusing to send it the burn share")
        return vector

    def to_dict(self) -> dict:
        return {"format": RESULT_FORMAT, "round_id": self.round_id, "void": self.void,
                "winner": self.winner, "evaluated_at": self.evaluated_at,
                "seconds": self.seconds, "rules": self.rules, "burn_rate": self.burn_rate,
                "burn_uid": self.burn_uid,
                "models": [asdict(e) for e in self.entries]}


def rules(policy: ScoringPolicy | None) -> dict:
    """What a result was computed under, recorded with it: the round's settings
    plus everything fixed in code."""
    return {
        "spec_version": __spec_version__,
        "python": platform.python_version(),
        "unicode": unicodedata.unidata_version,
        "settings": policy.to_dict() if policy is not None else None,
        # Everything else the score depends on is in the settings above.
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# --------------------------------------------------------------------- inputs


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(f"cannot read {path}: {exc}") from None


def load_policy(files: RoundFiles) -> ScoringPolicy:
    """The round's scoring settings, as sync verified and stored them."""
    path = files.dir / SETTINGS_FILE
    if not path.is_file():
        raise EvaluationError(f"{path} is missing; sync the round again")
    try:
        return ScoringPolicy.load(files.dir)
    except (OSError, ValueError, SettingsError) as exc:
        raise EvaluationError(f"{path}: {exc}") from None


PAST_WINNERS_FILE = "past_winners.json"


def past_winners(files: RoundFiles) -> list[PastWinner]:
    """Earlier rounds' winners: the API's signed list synced with the round's
    models. A round synced without one (a test, a hand-made round) falls back to
    this validator's own earlier results, which other validators may not share."""
    path = files.dir / PAST_WINNERS_FILE
    if path.is_file():
        doc = _read_json(path)
        try:
            return sorted((PastWinner(int(w["round_id"]), str(w["hotkey"]),
                                      str(w["weights_sha256"]), w.get("content_sha256"))
                           for w in doc["winners"] if int(w["round_id"]) < files.round_id),
                          key=lambda w: w.round_id)
        except (KeyError, TypeError, ValueError) as exc:
            raise EvaluationError(f"{path}: {exc}") from None
    log.warning("round %s: no %s; ruling out past winners from this validator's own results",
                files.round_id, PAST_WINNERS_FILE)
    return _local_past_winners(files)


def _local_past_winners(files: RoundFiles) -> list[PastWinner]:
    found = []
    rounds_dir = files.dir.parent
    if not rounds_dir.is_dir():
        return found
    for child in rounds_dir.iterdir():
        if not child.name.isdigit() or int(child.name) >= files.round_id:
            continue
        path = child / RESULT_FILE
        if not path.is_file():
            continue
        doc = _read_json(path)
        hotkey = doc.get("winner")
        if not hotkey:
            continue
        for model in doc.get("models", []):
            if model.get("hotkey") == hotkey and model.get("weights_sha256"):
                found.append(PastWinner(int(child.name), hotkey, model["weights_sha256"],
                                        model.get("content_sha256")))
    return sorted(found, key=lambda w: w.round_id)


BLACKLIST_FILE = "blacklist.json"


def blacklist(files: RoundFiles) -> frozenset[str]:
    """The coldkeys barred from the round: the API's signed list synced with the
    round's models. A round synced without one (synced before the API sent it,
    a test, a hand-made round) bars nobody."""
    path = files.dir / BLACKLIST_FILE
    if not path.is_file():
        log.warning("round %s: no %s; no coldkey is barred", files.round_id, BLACKLIST_FILE)
        return frozenset()
    doc = _read_json(path)
    coldkeys = doc.get("coldkeys")
    if doc.get("round_id") != files.round_id or not isinstance(coldkeys, list) \
            or not all(isinstance(c, str) for c in coldkeys):
        raise EvaluationError(f"{path}: not round {files.round_id}'s list of coldkeys; "
                              "sync the round again")
    return frozenset(coldkeys)


def load_entries(files: RoundFiles) -> list[ModelEntry]:
    """The round's models from their signed receipts, in receipt order."""
    listing = _read_json(files.dir / "submissions.json")
    entries = []
    for sub in listing.get("submissions", []):
        body = (sub.get("receipt") or {}).get("body") or {}
        entries.append(ModelEntry(
            hotkey=body.get("hotkey") or sub["hotkey"], coldkey=body.get("coldkey"),
            architecture=body.get("architecture") or sub.get("architecture") or "",
            weights_sha256=body.get("weights_sha256") or sub["weights_sha256"],
            completed_at=body.get("completed_at") or sub.get("completed_at"),
            spec_sha256=body.get("spec_sha256")))
    order = winner.receipt_order([winner.Candidate(e.hotkey, e.completed_at, 0.0) for e in entries])
    position = {c.hotkey: i for i, c in enumerate(order)}
    return sorted(entries, key=lambda e: position[e.hotkey])


def load_clips(files: RoundFiles) -> tuple[list[inference.Clip], list[str]]:
    """The round's clips, in manifest order, and their English, cleaned."""
    try:
        manifest = Manifest.from_dict(_read_json(files.dir / "eval" / "manifest.json"))
    except EvalFormatError as exc:
        raise EvaluationError(f"round {files.round_id}: {exc}") from None
    if manifest.round_id != files.round_id:
        raise EvaluationError(f"the clips on disk are round {manifest.round_id}'s")
    clips, references = [], []
    for clip in manifest.clips:
        path = files.dir / "eval" / "clips" / f"{clip.index:04d}.mp4"
        if not path.is_file():
            raise EvaluationError(f"{path} is missing; sync the round again")
        clips.append(inference.Clip(clip.index, path, clip.duration_s))
        references.append(text.clean(clip.reference))
    return clips, references


# --------------------------------------------------------------------- stages


def check_weights(files: RoundFiles, entries: list[ModelEntry], *,
                  specs: Mapping[str, ArchitectureSpec],
                  history: list[PastWinner] = (),
                  barred: frozenset[str] = frozenset(),
                  max_abs_weight: float = C.MAX_ABS_WEIGHT) -> None:
    """Stage 1: blacklisted coldkeys, duplicates, past winners, layout,
    non-finite values.

    A model is out when its receipt's coldkey is in ``barred``, when it is an
    earlier round's winner (the same file or the same numbers) or an earlier
    receipt's model in this round (likewise). A barred model still counts as
    the first receipt of its file, so the same file sent again from another
    coldkey is a duplicate, not a way around the blacklist.
    """
    from signet.evaluation import weights as W

    by_file = {w.weights_sha256: w for w in history}
    by_content = {w.content_sha256: w for w in history if w.content_sha256}
    first_file: dict[str, str] = {}
    for entry in entries:
        if entry.coldkey in barred:
            entry.rule_out(f"{BLACKLISTED}: coldkey {entry.coldkey} is on the owner's blacklist")
            first_file.setdefault(entry.weights_sha256, entry.hotkey)
        elif entry.weights_sha256 in by_file:
            past = by_file[entry.weights_sha256]
            entry.rule_out(f"{PAST_WINNER}: the same file as round {past.round_id}'s winner "
                           f"{past.hotkey}", copy_of=past.hotkey)
        elif entry.weights_sha256 in first_file:
            earlier = first_file[entry.weights_sha256]
            entry.rule_out(f"{DUPLICATE}: the same file as {earlier}", copy_of=earlier)
        else:
            first_file[entry.weights_sha256] = entry.hotkey
        if not files.model_path(entry.hotkey).is_file():
            raise EvaluationError(f"{files.model_path(entry.hotkey)} is missing; sync again")

    for arch in sorted({e.architecture for e in entries if e.valid}):
        spec = specs.get(arch)
        if spec is None:
            raise EvaluationError(f"no published spec for architecture {arch!r}; upgrade signet")
        accepted = {e.spec_sha256 for e in entries if e.architecture == arch and e.spec_sha256}
        if accepted - {spec.sha256}:
            raise EvaluationError(f"the API accepted {arch} models against spec "
                                  f"{sorted(accepted)}, this package has {spec.sha256}; "
                                  "upgrade signet")
        group = [e for e in entries if e.valid and e.architecture == arch]
        try:
            scan = W.scan_round({e.hotkey: files.model_path(e.hotkey) for e in group},
                                [e.hotkey for e in group], spec, max_abs=max_abs_weight)
        except OSError as exc:
            raise EvaluationError(f"reading this round's weights failed: {exc}") from None
        first_content: dict[str, str] = {}
        for entry in group:
            entry.content_sha256 = scan.content_sha256.get(entry.hotkey)
            if entry.hotkey in scan.problems:
                entry.rule_out(scan.problems[entry.hotkey])
            elif entry.content_sha256 in by_content:
                past = by_content[entry.content_sha256]
                entry.rule_out(f"{PAST_WINNER}: the same weights as round {past.round_id}'s "
                               f"winner {past.hotkey}", copy_of=past.hotkey)
            elif entry.content_sha256 in first_content:
                earlier = first_content[entry.content_sha256]
                entry.rule_out(f"{DUPLICATE}: the same weights as {earlier}", copy_of=earlier)
            else:
                first_content[entry.content_sha256] = entry.hotkey


def run_models(files: RoundFiles, entries: list[ModelEntry], clips: list[inference.Clip], *,
               runtime_loader: Callable[[str], inference.Runtime], policy: ScoringPolicy,
               clock: Callable[[], float],
               heartbeat: Callable[[], None] | None = None) -> dict[str, list[str]]:
    """Stage 2: every valid model on every clip. Returns hotkey -> cleaned outputs.

    ``heartbeat`` is called before each model: a round can take hours, and the
    caller has weights to keep alive meanwhile."""
    runtimes: dict[str, inference.Runtime] = {}
    outputs: dict[str, list[str]] = {}
    for entry in entries:
        if not entry.valid:
            continue
        if heartbeat is not None:
            heartbeat()
        if entry.architecture not in runtimes:
            try:
                runtime = runtime_loader(entry.architecture)
                if hasattr(runtime, "prepare"):      # once per round, outside every timer
                    runtime.prepare(clips, files.dir / "features" / entry.architecture)
            except inference.NoRuntime as exc:
                raise EvaluationError(str(exc)) from None
            except Exception as exc:  # noqa: BLE001 - the network's own code failed here
                raise EvaluationError(f"the {entry.architecture} runtime failed to start: "
                                      f"{type(exc).__name__}: {exc}") from None
            runtimes[entry.architecture] = runtime
        _warm(files.model_path(entry.hotkey))
        try:
            outcome = inference.run_model(runtimes[entry.architecture],
                                          files.model_path(entry.hotkey), clips,
                                          time_limit=policy.eval_time_limit_seconds,
                                          max_bytes=policy.max_translation_bytes, clock=clock)
        except inference.ValidatorFault as exc:
            raise EvaluationError(f"{entry.hotkey}: this machine failed: {exc}") from None
        entry.seconds = outcome.seconds
        log.info("%s: %s in %.1fs%s", entry.hotkey, outcome.status, outcome.seconds,
                 f" ({outcome.detail})" if outcome.detail else "")
        if outcome.status != inference.OK:
            entry.rule_out(f"{outcome.status}: {outcome.detail}")
            continue
        cleaned = [text.clean(o) for o in outcome.outputs]
        if reason := winner.same_output_gate(cleaned, limit=policy.same_output_limit):
            entry.rule_out(reason)
            continue
        outputs[entry.hotkey] = cleaned
    return outputs


def score_outputs(entries: list[ModelEntry], outputs: Mapping[str, list[str]],
                  references: list[str],
                  metricx_loader: Callable[[ScoringPolicy], PairScorer],
                  policy: ScoringPolicy) -> None:
    """Stage 3: the clip gates, MetricX and chrF, each clip's score and each model's."""
    def gate(hyp: str, ref: str) -> str | None:
        return text.clip_gate(hyp, ref, min_ratio=policy.gate_min_length_ratio,
                              max_ratio=policy.gate_max_length_ratio,
                              slack_words=policy.gate_max_length_slack_words,
                              repeat_ngram=policy.gate_repeat_ngram,
                              repeat_limit=policy.gate_repeat_limit)

    gates = {h: [gate(hyp, ref) for hyp, ref in zip(outs, references, strict=True)]
             for h, outs in outputs.items()}
    rivals = scores.distractors(references, policy.grounding_distractors)
    wanted: set[tuple[str, str]] = set()
    for h, outs in outputs.items():
        for i, (hyp, gate_reason) in enumerate(zip(outs, gates[h], strict=True)):
            if gate_reason is None:
                wanted.add((hyp, references[i]))
                wanted.update((hyp, references[j]) for j in rivals[i])
    pairs = sorted(wanted)
    metricx: dict[tuple[str, str], float] = {}
    if pairs:
        try:
            scorer = metricx_loader(policy)
            started = time.monotonic()
            values = scorer.score_pairs(pairs)
        except Exception as exc:  # noqa: BLE001 - nothing here is a miner's doing
            raise EvaluationError(f"MetricX: {type(exc).__name__}: {exc}") from None
        if len(values) != len(pairs):
            raise EvaluationError(f"MetricX scored {len(values)} of {len(pairs)} pairs")
        metricx = dict(zip(pairs, values, strict=True))
        log.info("MetricX: %d pairs in %.1fs", len(pairs), time.monotonic() - started)
    chrf: dict[tuple[str, str], float] = {}

    def metrics(hyp: str, ref: str) -> tuple[float, float, float]:
        """Rounded MetricX, rounded chrF and q for one pair."""
        if (hyp, ref) not in chrf:
            chrf[(hyp, ref)] = scores.round_metric(
                scores.chrf(hyp, ref, char_order=policy.chrf_char_order,
                            word_order=policy.chrf_word_order, beta=policy.chrf_beta),
                policy.clip_metric_decimals)
        mx = scores.round_metric(metricx[(hyp, ref)], policy.clip_metric_decimals)
        cf = chrf[(hyp, ref)]
        return mx, cf, scores.clip_score(mx, cf, w_metricx=policy.score_weight_metricx)

    for entry in entries:
        if entry.hotkey not in outputs:
            continue
        clip_scores = []
        for i, (hyp, ref, gate) in enumerate(zip(outputs[entry.hotkey], references,
                                                 gates[entry.hotkey], strict=True)):
            record: dict = {"index": i, "output": hyp, "gate": gate,
                            "metricx": None, "chrf": None, "distractor_score": None,
                            "score": 0.0}
            q = 0.0
            if gate is None:
                mx, cf, q = metrics(hyp, ref)
                record.update(metricx=mx, chrf=cf)
                if rivals[i]:
                    best_rival = max(metrics(hyp, references[j])[2] for j in rivals[i])
                    record["distractor_score"] = round(best_rival, 4)
                    if best_rival >= q:
                        record["gate"], q = text.NOT_GROUNDED, 0.0
                record["score"] = round(q, 4)
            clip_scores.append(q)
            entry.clips.append(record)
        entry.score = scores.model_score(clip_scores, policy.model_score_decimals)


# --------------------------------------------------------------------- the round


#: Set on a validator to ``SIGNET_MAX_WINNING_SCORE`` to cap the winning score
#: without the value ever reaching the signed settings, the API or the chain.
MAX_WINNING_SCORE_ENV = "SIGNET_MAX_WINNING_SCORE"


def _winning_ceiling(override: float | None, min_score: float) -> float:
    """This validator's private winning-score ceiling.

    From ``override`` when given (tests), else the ``SIGNET_MAX_WINNING_SCORE``
    environment variable, else no ceiling (``C.MAX_WINNING_SCORE``). A valid
    model scoring above it cannot win. The value is read from the validator's own
    environment so it never appears in the public settings a round is signed with.
    """
    if override is not None:
        value = float(override)
    else:
        raw = os.environ.get(MAX_WINNING_SCORE_ENV)
        if raw is None or not raw.strip():
            return C.MAX_WINNING_SCORE
        try:
            value = float(raw)
        except ValueError:
            raise EvaluationError(f"{MAX_WINNING_SCORE_ENV}={raw!r} is not a number") from None
    if not math.isfinite(value) or not min_score <= value <= C.MAX_WINNING_SCORE:
        raise EvaluationError(
            f"the winning-score ceiling {value} must be between the round's min_winning_score "
            f"({min_score}) and {C.MAX_WINNING_SCORE}")
    return value


def evaluate_round(files: RoundFiles, *, metricx_loader: Callable[[ScoringPolicy], PairScorer],
                   metricx_check: Callable[[ScoringPolicy], None] | None = None,
                   runtime_loader: Callable[[str], inference.Runtime] = inference.load_runtime,
                   specs: Mapping[str, ArchitectureSpec] | None = None,
                   policy: ScoringPolicy | None = None,
                   history: list[PastWinner] | None = None,
                   barred: frozenset[str] | None = None,
                   max_winning_score: float | None = None,
                   clock: Callable[[], float] = time.monotonic,
                   heartbeat: Callable[[], None] | None = None) -> RoundResult:
    """Score one synced round. ``policy`` defaults to the round's signed settings,
    ``history`` to the round's signed past-winners list and ``barred`` to the
    round's signed coldkey blacklist. ``metricx_check``
    and ``metricx_loader`` are given the policy: its MetricX checkpoint, pinned
    files and input length are the round's.

    ``max_winning_score`` is a private ceiling (default: this validator's
    ``SIGNET_MAX_WINNING_SCORE`` environment variable, or no ceiling): a valid
    model scoring above it cannot win, so a model whose score is too high to be
    honest translation does not take the round. It is read from the validator's
    own environment, never from the signed settings, so the value stays off the
    public API and the chain."""
    started = time.monotonic()
    status = files.status()
    if status.get("void"):
        log.warning("round %s is void: no evaluation data was released", files.round_id)
        return RoundResult(files.round_id, True, None, [], _now(), 0.0, rules(policy))
    if not (status.get("models") and status.get("eval")):
        raise EvaluationError(f"round {files.round_id} is not synced yet "
                              "(signet validator sync)")
    policy = load_policy(files) if policy is None else policy
    ceiling = _winning_ceiling(max_winning_score, policy.min_winning_score)
    if unicodedata.unidata_version != policy.unicode_version:
        raise EvaluationError(
            f"this Python has Unicode {unicodedata.unidata_version}; the round's settings "
            f"clean translations with Unicode {policy.unicode_version} (15.0.0 is Python "
            "3.12), and a different version can clean a model's output differently. Run the "
            "validator on a Python with that Unicode version")
    history = past_winners(files) if history is None else history
    barred = blacklist(files) if barred is None else frozenset(barred)
    if metricx_check is not None:
        try:
            metricx_check(policy)
        except Exception as exc:  # noqa: BLE001
            raise EvaluationError(f"MetricX: {exc}") from None
    entries = load_entries(files)
    clips, references = load_clips(files)
    log.info("round %s: %d model(s), %d clip(s)", files.round_id, len(entries), len(clips))

    try:
        check_weights(files, entries, specs=published_specs() if specs is None else specs,
                      history=history, barred=barred, max_abs_weight=policy.max_abs_weight)
        outputs = run_models(files, entries, clips, runtime_loader=runtime_loader,
                             policy=policy, clock=clock, heartbeat=heartbeat)
        score_outputs(entries, outputs, references, metricx_loader, policy)
    finally:
        release_gpu_memory()

    best = winner.pick_winner([winner.Candidate(e.hotkey, e.completed_at, e.score)
                               for e in entries if e.valid and e.score is not None],
                              min_score=policy.min_winning_score,
                              max_score=ceiling,
                              tie_epsilon=policy.tie_epsilon)
    if ceiling < C.MAX_WINNING_SCORE:
        over_ceiling = [e for e in entries if e.valid and e.score is not None
                        and e.score > ceiling + 1e-9]
        if over_ceiling:
            log.info("round %s: %d model(s) scored above the private ceiling and cannot win: %s",
                     files.round_id, len(over_ceiling),
                     ", ".join(f"{e.hotkey[:8]} {e.score}" for e in over_ceiling))
    result = RoundResult(files.round_id, False, best.hotkey if best else None, entries, _now(),
                         round(time.monotonic() - started, 3), rules(policy),
                         burn_rate=policy.burn_rate, burn_uid=policy.burn_uid)
    log.info("round %s: winner %s", files.round_id, result.winner or "none (all to the burn)")
    return result


def release_gpu_memory() -> None:
    """Hand the GPU memory a round used back to the driver.

    PyTorch keeps the memory of freed tensors reserved for its own reuse. A
    validator runs for days and scores for minutes a day, so without this the
    round's MetricX (about 25 GB) and features stay held by the process between
    rounds, out of reach of anything else on the GPU. Only the CUDA context
    remains. Without torch, or before CUDA was ever used, there is nothing to do.
    """
    import gc

    gc.collect()                      # a model in a reference cycle frees only now
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        log.info("GPU memory released: %.1f GiB still reserved",
                 torch.cuda.memory_reserved() / (1 << 30))


def _warm(path: Path) -> None:
    """Read a weights file once, untimed, so its time limit is not spent on the disk."""
    try:
        with open(path, "rb") as fh:
            while fh.read(16 << 20):
                pass
    except OSError as exc:
        raise EvaluationError(f"cannot read {path}: {exc}") from None


def write_result(files: RoundFiles, result: RoundResult) -> Path:
    """Write ``result.json`` so that a crash leaves the old file or the whole new
    one: the weights follow it, and a torn file would read as no result."""
    path = files.dir / RESULT_FILE
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(result.to_dict(), indent=1, sort_keys=True))
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)
    return path
