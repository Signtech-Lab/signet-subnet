"""A complete round, start to finish.

Two things are stubbed because they need external systems: artifact retrieval
(network) and sandboxed execution (a GPU, kernel namespaces, and a model that
takes minutes to load). Everything between them is the real pipeline — real
staging, real gate ordering, real metrics over real strings, real derangement,
real composite, real emission weights, real uid resolution and burn.

This is the test that catches a stage which computes something and then drops
it, or a rejection path that leaves a submission scoreable.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from signet.common import constants as C
from signet.common.chain import MetagraphView, NeuronView, resolve_weight_vector
from signet.scoring import gates
from signet.validator.round import RoundRunner
from tests.integration.test_round_end_to_end import build_corpus, manifest_for

pytestmark = pytest.mark.integration


class FakeExecutor:
    """Stands in for the sandbox. Each hotkey has a scripted behaviour."""

    class Config:
        """Enough of SandboxConfig for the runner to resolve a runtime."""

        def runtime_for(self, profile):
            return Path("/runtimes") / profile

    def __init__(self, behaviour: dict[str, str]):
        self.behaviour = behaviour
        self.config = self.Config()
        self.verified: list[str] = []
        self.runs: list[str] = []
        #: Every runtime a run was handed, so a retry that resolves it
        #: differently — or not at all — is visible.
        self.runtimes: list[object] = []
        self.crashed_once: set[str] = set()

    def ensure_runtime(self, profile):
        self.verified.append(profile)
        return True, "58 packages"

    def run_parameter_count(self, runtime, model_dir, entry, scratch, seed):
        hotkey = Path(scratch).name
        declared = self.declared[hotkey]
        style = self.behaviour.get(hotkey)
        if style == "misdeclared":
            return int(declared * 1.5), "traversed", False   # loads far more than it says
        if style == "overcap":
            return 70_000_000_000, "traversed", False
        if style == "unloadable":
            return None, "model did not load: ImportError: no module named 'signet_model'", True
        if style == "uncountable":
            return None, "count wrote no usable record", False
        return declared, "traversed", False

    def run_determinism_fixture(self, runtime, model_dir, entry, fixture_dir,
                                scratch, seed, video_seconds):
        hotkey = Path(scratch).name
        if self.behaviour.get(hotkey) == "nondeterministic":
            return False, "two runs produced different output"
        return True, "byte-identical"

    def run(self, runtime, model_dir, entry, clips_dir, output_dir, seed, video_seconds):
        from signet.validator.executor import ExecutionResult

        hotkey = Path(output_dir).parent.name
        self.runs.append(hotkey)
        self.runtimes.append(runtime)
        style = self.behaviour.get(hotkey, "perfect")

        if style == "crashes_once" and hotkey not in self.crashed_once:
            # A host-side crash: no output written, which is what the round
            # retries once before publishing R13.
            self.crashed_once.add(hotkey)
            return ExecutionResult(
                exit_code=1, wall_clock_seconds=0.1, stdout="", stderr="killed",
                output_path=None, diagnostics=["exit 1: killed"],
            )

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / "predictions.jsonl"

        clip_ids = sorted(p.stem for p in Path(clips_dir).glob("*.mp4"))
        references = self.references

        with open(out, "w", encoding="utf-8") as fh:
            for clip_id in clip_ids:
                if style == "bluffer":
                    text = "So the next thing you are going to want to do is a bit of that."
                elif style == "near_perfect":
                    # Two genuinely distinct models that score alike. It differs
                    # from "perfect" on one clip of the round: nowhere near a
                    # significant advantage, but enough that they are not the
                    # same model. Byte-identical output is one model under two
                    # hotkeys, which the duplicate rule collapses.
                    text = (
                        references[clip_id] + "."
                        if clip_id == clip_ids[0] else references[clip_id]
                    )
                else:
                    text = references[clip_id]
                fh.write(json.dumps({"clip_id": clip_id, "translation": text}) + "\n")

        return ExecutionResult(
            exit_code=0,
            wall_clock_seconds=video_seconds * 1.5,  # comfortably inside budget
            stdout="", stderr="",
            output_path=out,
        )


@pytest.fixture
def round_setup(tmp_path, monkeypatch):
    corpus = build_corpus()

    clips_root = tmp_path / "corpus"
    clips_root.mkdir()
    # Every clip in the pool must exist on disk; the runner refuses otherwise.
    for clip in corpus.clips:
        (clips_root / f"{clip.clip_id}.mp4").write_bytes(b"stub")

    references = {c.clip_id: c.reference for c in corpus.clips}

    # Artifact retrieval: pretend every declared file verified.
    class FakeFetcher:
        def __init__(self, cache_dir):
            self.cache_dir = Path(cache_dir)

        def fetch(self, manifest):
            target = self.cache_dir / manifest.model.repo.replace("/", "__")
            target.mkdir(parents=True, exist_ok=True)
            return target, [
                gates.gate_weights_reachable(True),
                gates.gate_weight_hashes(True, []),
            ]

    monkeypatch.setattr("signet.validator.fetch.ArtifactFetcher", FakeFetcher)


    return corpus, clips_root, references, tmp_path


def run_round(round_setup, behaviour: dict[str, str], previous_leader: str | None = None,
              round_id: int = 1):
    corpus, clips_root, references, tmp_path = round_setup
    executor = FakeExecutor(behaviour)
    executor.references = references

    runner = RoundRunner(
        corpus=corpus, executor=executor, workdir=tmp_path / "state",
        clips_root=clips_root, with_bleurt=False,
    )
    manifests = {hk: manifest_for(hk) for hk in behaviour}
    executor.declared = {hk: m.declaration.total_parameters for hk, m in manifests.items()}
    return runner.run(round_id=round_id, manifests=manifests, previous_leader=previous_leader), executor


class TestFullRound:
    def test_honest_submission_scores_and_is_paid(self, round_setup):
        result, executor = run_round(round_setup, {"alice": "perfect"})

        assert len(result.scores) == 1
        score = result.scores[0]
        assert not score.rejected, f"{score.rejection_code}: {score.rejection_detail}"
        assert score.s_total > 0.0
        assert score.grounding_ratio_canary >= C.MIN_CANARY_GROUNDING_RATIO
        assert result.weights["alice"] > 0.0
        assert result.leader == "alice"

    def test_every_gate_is_recorded_on_the_success_path(self, round_setup):
        result, _ = run_round(round_setup, {"alice": "perfect"})
        names = {g.name for g in result.scores[0].gates}
        # If a gate stops being appended, its protection is silently gone.
        assert {
            "weights_reachable", "weight_hashes", "runtime_available", "model_loaded",
            "parameter_declaration", "determinism",
            "sandbox_ran", "no_egress", "wallclock", "output_wellformed",
            "fields_present", "clip_coverage",
            "grounding",
        } <= names

    def test_bluffer_is_rejected_end_to_end(self, round_setup):
        result, _ = run_round(round_setup, {"alice": "perfect", "mallory": "bluffer"})
        by_hotkey = {s.hotkey: s for s in result.scores}

        assert by_hotkey["mallory"].rejected
        assert by_hotkey["mallory"].rejection_code == "R14"
        assert result.weights["mallory"] == 0.0
        assert not by_hotkey["alice"].rejected

    def test_nondeterministic_submission_never_reaches_execution(self, round_setup):
        result, executor = run_round(round_setup, {"flaky": "nondeterministic"})
        assert result.scores[0].rejection_code == "R06"
        # The expensive run must not have happened.
        assert "flaky" not in executor.runs

    def test_model_that_does_not_load_is_rejected_R03(self, round_setup):
        # The runtime is the network's and is published; a model that cannot be
        # instantiated in it is the submission's failure, not the validator's.
        result, executor = run_round(round_setup, {"broken": "unloadable"})
        score = result.scores[0]
        assert score.rejected and score.rejection_code == "R03"
        assert executor.runs == []

    def test_round_is_reproducible(self, round_setup):
        first, _ = run_round(round_setup, {"alice": "perfect"})
        # A second runner over the same corpus and round id must agree. The
        # corpus history advanced, but the draw is seeded from the round.
        corpus, clips_root, references, tmp_path = round_setup
        corpus.history.clear()
        second, _ = run_round(round_setup, {"alice": "perfect"})
        assert first.scores[0].s_total == pytest.approx(second.scores[0].s_total)


class TestRoundToWeights:
    def test_weights_resolve_and_burn_the_remainder(self, round_setup):
        result, _ = run_round(round_setup, {"alice": "perfect", "mallory": "bluffer"})

        view = MetagraphView(
            netuid=1, block=1, owner_hotkey="owner",
            neurons=[
                NeuronView(0, "owner", 1.0, True),
                NeuronView(1, "alice", 1.0, False),
                NeuronView(2, "mallory", 1.0, False),
            ],
            submissions=[],
        )
        uids, values = resolve_weight_vector(result.weights, view)

        assert sum(values) == pytest.approx(1.0)
        assert 2 not in uids                      # the rejected miner is unpaid
        assert values[uids.index(0)] > 0.0        # remainder burned to the owner


class TestTraversalAndFrameRate:
    def test_parameter_count_is_taken_by_traversal_and_recorded(self, round_setup):
        result, _ = run_round(round_setup, {"honest": "perfect"})
        score = result.scores[0]
        assert not score.rejected
        assert score.counted_parameters == manifest_for("honest").declaration.total_parameters
        names = [g.name for g in score.gates]
        assert "parameter_declaration" in names

    def test_misdeclared_parameters_are_rejected_R05(self, round_setup):
        result, executor = run_round(round_setup, {"liar": "misdeclared"})
        score = result.scores[0]
        assert score.rejected and score.rejection_code == "R05"
        assert executor.runs == []  # never executed on the held-out set


    def test_uncountable_is_infrastructure_not_misdeclaration(self, round_setup):
        result, _ = run_round(round_setup, {"odd": "uncountable"})
        assert result.scores[0].rejection_code == "R13"


class TestLeadershipStability:
    def test_per_clip_scores_are_published(self, round_setup):
        result, _ = run_round(round_setup, {"honest": "perfect"})
        per_clip = result.scores[0].per_clip
        assert len(per_clip) == sum(C.SLICE_SIZES[s] for s in C.MAIN_SLICES)
        assert "per_clip" in result.scores[0].to_dict()

    def test_equal_challenger_does_not_take_the_lead(self, round_setup):
        # Two distinct models scoring within noise of each other: no significant
        # advantage, so the incumbent keeps the lead whichever sorts first.
        # They must differ somewhere — byte-identical output is one model under
        # two hotkeys, which the duplicate rule collapses.
        result, _ = run_round(round_setup, {"alpha": "perfect", "beta": "near_perfect"},
                              previous_leader="beta")
        assert not any(s.rejected for s in result.scores), [
            (s.hotkey, s.rejection_code) for s in result.scores
        ]
        assert result.leader == "beta"

    def test_the_same_model_twice_is_collapsed_not_ranked_twice(self, round_setup):
        """The arena pays by rank, so two hotkeys sharing one model would take
        two ranks. Only the earlier commitment is scored."""
        result, _ = run_round(round_setup, {"alpha": "perfect", "beta": "perfect"},
                              previous_leader=None)
        rejected = [s for s in result.scores if s.rejected]
        assert len(rejected) == 1, [(s.hotkey, s.rejection_code) for s in result.scores]
        assert rejected[0].rejection_code == "R15"
        assert result.weights[rejected[0].hotkey] == 0.0

    def test_absent_incumbent_cannot_defend(self, round_setup):
        result, _ = run_round(round_setup, {"alpha": "perfect"}, previous_leader="gone")
        assert result.leader == "alpha"

    def test_significantly_better_challenger_takes_the_lead(self, round_setup):
        result, _ = run_round(round_setup, {"alpha": "perfect", "beta": "bluffer"},
                              previous_leader="beta")
        # The bluffer is rejected (R14) and so cannot defend; the honest model leads.
        assert result.leader == "alpha"




class TestExecutionRetry:
    """A crash may be the host's or the submission's, so a failed run is retried
    once before R13 is published."""

    def test_a_crash_is_retried_and_the_submission_still_scores(self, round_setup):
        result, executor = run_round(round_setup, {"alice": "crashes_once"})

        assert executor.runs.count("alice") == 2, "the failed run was not retried"
        score = result.scores[0]
        assert not score.rejected, (
            f"a submission that succeeded on retry was rejected: "
            f"{score.rejection_code} {score.rejection_detail}"
        )

    def test_the_retry_runs_the_same_runtime_as_the_first_attempt(self, round_setup):
        """The bug this exists for: the retry passed a variable that no longer
        existed, so the whole path raised `NameError` and surfaced as R13 —
        charged to the miner, on a validator-side crash, with every test green
        because nothing ever made the first run fail."""
        _result, executor = run_round(round_setup, {"alice": "crashes_once"})

        assert len(executor.runtimes) == 2
        assert executor.runtimes[0] == executor.runtimes[1], (
            "the retry executed a different runtime than the first attempt"
        )
        assert executor.runtimes[0] is not None
