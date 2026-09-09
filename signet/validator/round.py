"""The round pipeline.

One round is: freeze the commitments, draw clips, then for each submission
fetch, verify, audit, execute, score. Rank, compute emission weights, publish
the record.

Ordering here is not stylistic. Gates are evaluated cheapest-first so a
submission that will be rejected anyway is rejected before the validator pulls
twelve gigabytes of weights or spends GPU-minutes on it, and the grounding gate
runs last because it is the only one that needs a fully scored round.

The pipeline is written to be re-runnable. Given the same round id, the same
corpus and the same commitments, it draws the same clips, deranges the same way
and produces the same scores: which is what makes a dispute settleable by
re-execution rather than by argument.
"""

from __future__ import annotations

import logging
import os
import queue
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, is_dataclass, replace
from pathlib import Path

from signet.audit.bundle import corpus_commitment
from signet.common import constants as C
from signet.common.schemas import (
    ClipPrediction,
    GateVerdict,
    Manifest,
    SliceScores,
    SubmissionScore,
)
from signet.holdout.corpus import Corpus, CorpusError, RoundDraw
from signet.scoring import gates
from signet.scoring.aggregate import composite
from signet.scoring.bootstrap import resolve_leader
from signet.scoring.duplicates import files_digest, find_duplicates, output_digest
from signet.scoring.emissions import compute_emissions
from signet.scoring.environment import scoring_environment
from signet.scoring.grounding import deranged_references
from signet.validator import runtime_env
from signet.validator.executor import SandboxExecutor, parse_predictions

log = logging.getLogger(__name__)


@dataclass
class RoundResult:
    """Everything a round produced, ready to publish."""

    round_id: int
    scores: list[SubmissionScore] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    leader: str | None = None
    abstained: bool = False
    abstain_reason: str = ""
    scoring_environment: dict = field(default_factory=dict)
    #: The environment submissions were *executed* in, profile name to digest of
    #: what was installed. Distinct from ``scoring_environment``, which is the
    #: validator's own stack and decides the numbers; this decides what the model
    #: ran against. Recorded because a lock digest cannot pin the C libraries
    #: underneath it: what it can do is let two validators who scored the same
    #: submission differently be shown to have run different environments, later,
    #: from the published record alone.
    runtime_environment: dict = field(default_factory=dict)
    #: Merkle root over this round's references, fixed at draw time. Published
    #: so a validator cannot decide the references after seeing the outputs;
    #: the references themselves stay in the pool. See signet/audit/.
    corpus_commitment: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "round_id": self.round_id,
            # What produced these numbers. A re-scorer that matches this can
            # expect the same values; one that does not knows why it differs.
            "scoring_environment": self.scoring_environment,
            # What the submissions themselves executed in.
            "runtime_environment": self.runtime_environment,
            # What they were scored against, without disclosing it.
            "corpus_commitment": self.corpus_commitment,
            "abstained": self.abstained,
            "abstain_reason": self.abstain_reason,
            "leader": self.leader,
            "weights": self.weights,
            "submissions": [s.to_dict() for s in self.scores],
        }


def per_clip_scores(
    predictions: dict[str, ClipPrediction], draw: RoundDraw, with_bleurt: bool
) -> dict[str, float]:
    """Translation quality per main-slice clip, for the leadership bootstrap."""
    from signet.scoring.aggregate import clip_quality
    from signet.scoring.metrics import sentence_scores

    out: dict[str, float] = {}
    for slice_name in C.MAIN_SLICES:
        clips = draw.clips[slice_name]
        hypotheses = [predictions[c.clip_id].translation for c in clips]
        references = [c.reference for c in clips]
        for clip, metrics in zip(clips, sentence_scores(hypotheses, references, with_bleurt),
                                 strict=True):
            out[clip.clip_id] = clip_quality(metrics)
    return out


def score_predictions(
    predictions: dict[str, ClipPrediction],
    draw: RoundDraw,
    round_id: int,
    with_bleurt: bool = True,
) -> dict[str, SliceScores]:
    """Metric values per slice, including the deranged-reference denominators.

    Hypotheses are assembled in the draw's clip order, and a clip the submission
    omitted contributes an empty hypothesis rather than being dropped. Dropping
    it would let a submission raise its average by declining the clips it finds
    hard: the clip-coverage gate already rejects that, but scoring must not
    depend on a gate elsewhere having fired.
    """
    from signet.scoring.metrics import score_all

    out: dict[str, SliceScores] = {}
    for slice_name, clips in draw.clips.items():
        references = [c.reference for c in clips]
        hypotheses = [
            predictions[c.clip_id].translation if c.clip_id in predictions else ""
            for c in clips
        ]

        true_scores = score_all(hypotheses, references, with_bleurt=with_bleurt)
        deranged = deranged_references(references, round_id, slice_name)
        floor_scores = score_all(hypotheses, deranged, with_bleurt=with_bleurt)

        out[slice_name] = SliceScores(
            slice_name=slice_name,
            n_clips=len(clips),
            bleu=true_scores.bleu,
            chrf=true_scores.chrf,
            bleurt=true_scores.bleurt,
            bleu_deranged=floor_scores.bleu,
            chrf_deranged=floor_scores.chrf,
            bleurt_deranged=floor_scores.bleurt,
        )
    return out


class RoundRunner:
    """Executes one scoring round end to end."""

    def __init__(
        self,
        corpus: Corpus,
        executor: SandboxExecutor,
        workdir: Path,
        clips_root: Path,
        with_bleurt: bool = True,
        concurrency: int | None = None,
        slots: list[SandboxExecutor] | None = None,
    ):
        self.corpus = corpus
        self.executor = executor
        self.workdir = Path(workdir)
        #: Where the full private corpus lives. Distinct from the per-round clip
        #: directory: the sandbox sees only the round's draw, never the pool.
        self.clips_root = Path(clips_root)
        self.with_bleurt = with_bleurt
        #: Profile name -> digest of the environment it actually resolved to on
        #: this host, accumulated as submissions name profiles and copied into
        #: the round record.
        self._runtimes: dict[str, str] = {}

        #: Submissions executed at once, one GPU each.
        #:
        #: Execution dominates a round: model load, a two-run determinism
        #: fixture and 300 clips run into minutes per submission, while scoring
        #: the output takes seconds. A validator with four cards and one
        #: submission per card finishes a round in roughly a quarter of the
        #: time, and throughput is what bounds a round at 64 submissions.
        #:
        #: The protocol gives a submission ``SUBMISSION_GPU_COUNT`` GPUs, so the
        #: slots are the host's cards divided by that. Each slot gets its own
        #: executor pinned to its own cards: two submissions must never land on
        #: one card, or each sees less memory than the budget promised and the
        #: verdicts stop being about the models.
        self._slots = list(slots) if slots else self._build_slots(concurrency)

        #: Metric computation is serialised regardless of concurrency. BLEURT is
        #: one cached CUDA model shared by the process, and driving a single
        #: torch module from several threads is not something to assume is safe
        #: when the output is a consensus number. Scoring is seconds against
        #: minutes of execution, so serialising it costs almost nothing.
        self._metric_lock = threading.Lock()
        self._runtime_lock = threading.Lock()

    def _build_slots(self, concurrency: int | None) -> list[SandboxExecutor]:
        """One executor per concurrent submission, each pinned to its own cards.

        Only a real sandbox can be pinned to a card, so a caller that supplied
        something else, a stub in a test, a wrapper of its own, gets exactly
        what it supplied and a serial round. Splitting an executor this code
        does not understand across GPUs would be guessing.
        """
        import glob

        if not isinstance(self.executor, SandboxExecutor) or not is_dataclass(
            self.executor.config
        ):
            return [self.executor]

        cards = sorted(
            int(path.rsplit("nvidia", 1)[1]) for path in glob.glob("/dev/nvidia[0-9]*")
        )
        per = max(1, C.SUBMISSION_GPU_COUNT)
        available = len(cards) // per
        wanted = available if concurrency is None else max(1, concurrency)
        slots_wanted = max(1, min(wanted, available)) if available else 1

        if not cards or slots_wanted <= 1:
            # One slot: the executor the caller supplied, with whatever device
            # selection it was configured with.
            return [self.executor]

        base = self.executor.config
        slots = []
        for index in range(slots_wanted):
            devices = ",".join(str(c) for c in cards[index * per:(index + 1) * per])
            slots.append(SandboxExecutor(replace(base, gpu_devices=devices)))
        log.info("scoring %d submissions at a time, one per GPU slot", len(slots))
        return slots

    def _record_runtime(self, profile: str, root: Path) -> None:
        """Note what this host's copy of a runtime profile actually contains.

        Best effort by design: a digest that could not be computed must not void
        a round that ran fine. It is recorded evidence, not a gate: the gate is
        ``ensure_runtime``, which already refused anything that did not verify.
        """
        with self._runtime_lock:
            if profile in self._runtimes:
                return
            try:
                self._runtimes[profile] = runtime_env.environment_digest(root)
            except Exception as exc:  # pragma: no cover - depends on the host
                self._runtimes[profile] = f"unavailable: {type(exc).__name__}"
                log.warning("could not digest runtime %s: %s", profile, exc)

    def round_dir(self, round_id: int) -> Path:
        return self.workdir / f"round_{round_id:06d}"

    def stage_clips(self, round_id: int, draw: RoundDraw) -> Path:
        """Materialise the round's clips where the sandbox can bind them.

        The corpus holds every clip the subnet owns; a round scores 300 of them.
        The sandbox is given a directory containing exactly those, and nothing
        else: it must not be able to enumerate the rest of the corpus, and it
        must not be handed clips it will not be scored on.

        Hard-linked where the filesystem allows it, copied otherwise. A round's
        clips are read-only to the sandbox either way, so sharing an inode is
        safe and avoids duplicating tens of gigabytes every day.
        """
        clips_dir = self.round_dir(round_id) / "clips"
        clips_dir.mkdir(parents=True, exist_ok=True)

        missing: list[str] = []
        for clip in draw.all_clips():
            source = self.clips_root / f"{clip.clip_id}.mp4"
            target = clips_dir / f"{clip.clip_id}.mp4"
            if target.exists():
                continue
            if not source.is_file():
                missing.append(clip.clip_id)
                continue
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)

        if missing:
            # Scoring a round against clips the validator does not have would
            # fail every submission for a reason no miner caused.
            raise CorpusError(
                f"{len(missing)} drawn clips absent from {self.clips_root}: "
                f"{', '.join(missing[:5])}"
            )
        return clips_dir

    def stage_fixture(self, round_id: int, draw: RoundDraw) -> Path:
        """Build the determinism fixture from this round's own clips.

        Drawn from the round rather than from a fixed set, so a submission
        cannot special-case the fixture: it does not know which clips it will
        be. Kept small because it runs twice per submission, before any real
        scoring, purely to establish that two runs agree.
        """
        fixture_dir = self.round_dir(round_id) / "fixture"
        fixture_dir.mkdir(parents=True, exist_ok=True)

        clips_dir = self.round_dir(round_id) / "clips"
        for clip in draw.all_clips()[: C.DETERMINISM_FIXTURE_CLIPS]:
            source = clips_dir / f"{clip.clip_id}.mp4"
            target = fixture_dir / f"{clip.clip_id}.mp4"
            if target.exists() or not source.is_file():
                continue
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        staged = sorted(fixture_dir.glob("*.mp4"))
        if not staged:
            # Two runs over no clips produce two identical empty files, which
            # would pass R06 without the model executing once.
            raise CorpusError(
                f"determinism fixture is empty: none of the round's first "
                f"{C.DETERMINISM_FIXTURE_CLIPS} clips are present under {self.clips_root}"
            )
        return fixture_dir

    def run(
        self,
        round_id: int,
        manifests: dict[str, Manifest],
        previous_leader: str | None = None,
        commitment_blocks: dict[str, int] | None = None,
    ) -> RoundResult:
        result = RoundResult(
            round_id=round_id,
            scoring_environment=scoring_environment(with_bleurt=self.with_bleurt),
        )
        self._runtimes = {}

        draw = self.corpus.draw(round_id)
        # Committed here, before a single submission has run. That ordering is
        # the whole point: a root published after the outputs were seen would
        # prove nothing about which references the round actually used.
        result.corpus_commitment = corpus_commitment(
            {clip.clip_id: clip.reference for clip in draw.all_clips()}
        )
        clips_dir = self.stage_clips(round_id, draw)
        self.stage_fixture(round_id, draw)

        # Submissions run concurrently, one per GPU slot, because execution is
        # what a round costs. Nothing about the *result* depends on that: each
        # submission is scored from its own output against the same draw and the
        # same round_id, the scores are put back in hotkey order below, and the
        # metric calls are serialised. A round scored on four slots and the same
        # round scored on one produce the same record.
        ordered = sorted(manifests.items())
        available = queue.SimpleQueue()
        for slot in self._slots:
            available.put(slot)

        def score_one(item: tuple[str, Manifest]) -> SubmissionScore:
            hotkey, manifest = item
            slot = available.get()
            try:
                return self._score_one(round_id, hotkey, manifest, draw, clips_dir, slot)
            except Exception as exc:  # one submission must never void a round
                log.exception("scoring %s failed", hotkey)
                return SubmissionScore(
                    hotkey=hotkey, rejected=True, rejection_code="R13",
                    rejection_detail=f"validator error: {type(exc).__name__}: {exc}",
                )
            finally:
                available.put(slot)

        if len(self._slots) == 1:
            scores = [score_one(item) for item in ordered]
        else:
            with ThreadPoolExecutor(max_workers=len(self._slots)) as pool:
                scores = list(pool.map(score_one, ordered))

        # Hotkey order before anything reads them: which submission finished
        # first must not reach the published record. Sorted on the score's own
        # hotkey rather than by position, so this holds however the results
        # arrive; pairing them positionally would silently mislabel every score
        # the day someone switches to as_completed.
        result.scores = sorted(scores, key=lambda score: score.hotkey)

        # A failure that indicts this validator: its runtime, its disk, its
        # own exceptions: must not be charged to the miner. Emissions
        # exclude every rejected submission, so publishing R13 against one
        # would take a round's pay for an operator's bad night. The round
        # abstains instead and sets no weights. Decided after the fact and in
        # hotkey order, so which submission is named does not depend on which
        # slot happened to finish first.
        for score in result.scores:
            if score.rejection_code in gates.INFRASTRUCTURE_CODES:
                result.abstained = True
                result.abstain_reason = f"{score.hotkey}: {score.rejection_detail}"
                break

        # One model earns one rank. Submitting the same model under several
        # hotkeys would otherwise take ranks 1, 2 and 3 and roughly double the
        # arena take, paid for by everyone who submitted something different.
        self._collapse_duplicates(result, manifests, commitment_blocks or {})

        # What the submissions executed in, recorded after every profile the
        # round touched is known.
        result.runtime_environment = dict(sorted(self._runtimes.items()))

        result.weights = compute_emissions(result.scores)
        ranked = [
            s.hotkey for s in sorted(
                (s for s in result.scores if not s.rejected),
                key=lambda s: s.s_total, reverse=True,
            )
        ]
        # The leader changes only on a significant paired advantage over the
        # same clips; rank order itself is not subject to the test.
        main_clip_ids = [c.clip_id for name in C.MAIN_SLICES for c in draw.clips[name]]
        per_clip = {
            s.hotkey: [s.per_clip[cid] for cid in main_clip_ids]
            for s in result.scores
            if not s.rejected and all(cid in s.per_clip for cid in main_clip_ids)
        }
        result.leader = resolve_leader(ranked, per_clip, previous_leader, seed=round_id)
        return result

    def _collapse_duplicates(
        self,
        result: RoundResult,
        manifests: dict[str, Manifest],
        commitment_blocks: dict[str, int],
    ) -> None:
        """Reject later resubmissions of an already-scored model.

        Only scored submissions are compared. Including rejected ones would let
        a miner get a rival rejected by submitting a deliberately broken clone
        of them: the clone earns nothing either way, so there is nothing to
        gain by considering it here.
        """
        scored = [s for s in result.scores if not s.rejected]
        rows = [
            (
                s.hotkey,
                s.output_digest,
                files_digest(manifests[s.hotkey].model.files_sha256)
                if s.hotkey in manifests else "",
                commitment_blocks.get(s.hotkey, 0),
            )
            for s in scored
        ]
        duplicates = find_duplicates(rows)
        if not duplicates:
            return

        for score in scored:
            duplicate = duplicates.get(score.hotkey)
            if duplicate is None:
                continue
            verdict = gates.gate_unique_submission(False, duplicate.detail)
            score.gates.append(verdict)
            score.rejected = True
            score.rejection_code = verdict.code
            score.rejection_detail = duplicate.detail
            score.s_total = 0.0
            log.warning("%s: %s", score.hotkey, duplicate.detail)

    def _score_one(
        self,
        round_id: int,
        hotkey: str,
        manifest: Manifest,
        draw: RoundDraw,
        clips_dir: Path,
        executor: SandboxExecutor | None = None,
    ) -> SubmissionScore:
        from signet.validator.fetch import ArtifactFetcher

        executor = executor or self.executor
        score = SubmissionScore(hotkey=hotkey)
        verdicts: list[GateVerdict] = list(gates.admission_gates(manifest))
        if (failure := gates.first_failure(verdicts)) is not None:
            return _reject(score, verdicts, failure)

        fetcher = ArtifactFetcher(self.workdir / "artifacts")
        model_dir, fetch_verdicts = fetcher.fetch(manifest)
        verdicts.extend(fetch_verdicts)
        if (failure := gates.first_failure(verdicts)) is not None:
            return _reject(score, verdicts, failure)

        # The environment is the network's, named by the profile the manifest
        # asked for. A host that has not provisioned it, or whose copy does not
        # match the pinned lock, indicts this validator and not the submission,
        # so it raises into the round's infrastructure path.
        runtime = executor.config.runtime_for(manifest.model.runtime)
        available, detail = executor.ensure_runtime(manifest.model.runtime)
        if not available:
            raise RuntimeError(f"runtime {manifest.model.runtime!r} unusable: {detail}")
        verdicts.append(gates.gate_runtime_available(True, f"{manifest.model.runtime}: {detail}"))
        self._record_runtime(manifest.model.runtime, runtime)

        scratch = self.round_dir(round_id) / hotkey
        entry = manifest.model.entry

        # Load the model once, in the runtime it will translate in, and count
        # what it loaded by traversal. The manifest's figure is only checked
        # against this, never trusted.
        counted, count_detail, model_fault = executor.run_parameter_count(
            runtime, model_dir, entry, scratch, manifest.declared_seed,
        )
        if counted is None:
            if model_fault:
                verdicts.append(gates.gate_model_loaded(False, count_detail))
            else:
                verdicts.append(gates.gate("parameter_count", False, "R13", count_detail))
            return _reject(score, verdicts, gates.first_failure(verdicts))
        verdicts.append(gates.gate_model_loaded(True, count_detail))
        score.counted_parameters = counted
        verdicts.append(
            gates.gate_parameter_declaration(counted, manifest.declaration.total_parameters)
        )
        if (failure := gates.first_failure(verdicts)) is not None:
            return _reject(score, verdicts, failure)

        fixture_dir = self.round_dir(round_id) / "fixture"
        deterministic, detail = executor.run_determinism_fixture(
            runtime, model_dir, entry, fixture_dir, scratch,
            manifest.declared_seed,
            video_seconds=sum(c.duration_seconds for c in draw.all_clips()[:C.DETERMINISM_FIXTURE_CLIPS]),
        )
        verdicts.append(gates.gate_determinism(deterministic, detail))
        if (failure := gates.first_failure(verdicts)) is not None:
            return _reject(score, verdicts, failure)

        video_seconds = draw.total_video_seconds()
        execution = executor.run(
            runtime, model_dir, entry, clips_dir, scratch / "out",
            manifest.declared_seed, video_seconds,
        )
        if not execution.ok:
            # A crash may be the host's rather than the submission's, and the
            # two are not distinguishable from outside: one retry before the
            # failure is published as R13.
            log.warning("%s: execution failed (%s); retrying once",
                        hotkey, "; ".join(execution.diagnostics))
            execution = executor.run(
                runtime, model_dir, entry, clips_dir, scratch / "out",
                manifest.declared_seed, video_seconds,
            )
        score.compute_seconds = execution.wall_clock_seconds
        score.video_seconds = video_seconds

        verdicts.append(gates.gate_sandbox_ran(execution.ok, "; ".join(execution.diagnostics)))
        verdicts.append(gates.gate_no_egress(execution.egress_attempted))
        verdicts.append(gates.gate_wallclock(execution.wall_clock_seconds, video_seconds))
        if (failure := gates.first_failure(verdicts)) is not None:
            return _reject(score, verdicts, failure)

        expected = [c.clip_id for c in draw.all_clips()]
        predictions, output_verdicts = parse_predictions(execution.output_path, expected)
        verdicts.extend(output_verdicts)
        if (failure := gates.first_failure(verdicts)) is not None:
            return _reject(score, verdicts, failure)

        # Fingerprinted before scoring: two identical models produce identical
        # translations whatever their weights hash to, and that is what the
        # duplicate check compares.
        score.output_digest = output_digest(
            {cid: p.translation for cid, p in predictions.items()}
        )
        # Serialised: BLEURT is one cached CUDA model shared by the process, and
        # a consensus number is not the place to assume a torch module is safe
        # to drive from several threads. Seconds of work against minutes of
        # execution, so the round still parallelises where it matters.
        with self._metric_lock:
            score.slices = score_predictions(predictions, draw, round_id, self.with_bleurt)
            score.per_clip = per_clip_scores(predictions, draw, self.with_bleurt)
            composite(score)

        grounding = gates.gate_grounding(score.grounding_ratio_canary)
        verdicts.append(grounding)
        if not grounding.passed:
            # composite() has already zeroed the score; routing the rejection
            # through the gate keeps one place deciding, like every other stage.
            return _reject(score, verdicts, grounding)
        score.gates = verdicts
        return score


def _reject(
    score: SubmissionScore, verdicts: list[GateVerdict], failure: GateVerdict | None
) -> SubmissionScore:
    score.gates = verdicts
    score.rejected = True
    if failure is not None:
        score.rejection_code = failure.code
        score.rejection_detail = failure.detail
    score.s_total = 0.0
    return score
