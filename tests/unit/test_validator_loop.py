"""The validator's loop: which rounds it scores, in what order, and what weights it sets.

Everything around the loop is replaced by doubles: the API (which rounds are
closed and synced), the evaluation (a result per round, or a failure) and the
chain (block height, metagraph, set_weights). What is tested is the policy:

* a validator scores the newest synced round only (past winners come from the
  API), the reference validator every missed round oldest first within
  --catch-up, and a fresh validator starts at the newest closed round;
* a stale decision (a non-void round missed) sets nothing, and nothing a pass
  hits (a malformed answer, a corrupt file) ends the loop;
* weights follow the newest non-void result, are re-set every interval and at
  once when the result changes, and a void round changes nothing;
* a round this validator cannot evaluate stops weight setting until it can;
* the burn share is never sent to a UID that is not the owner's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from neurons.validator import Decision, Validator, newest_decision, round_ids
from signet.common import constants as C
from signet.common.chain import MetagraphView, NeuronView
from signet.evaldata.sync import CommitmentLog, RoundFiles
from signet.evaluation.round import EvaluationError, RoundResult
from signet.submission.client import ApiError

# ------------------------------------------------------------------- doubles


@dataclass
class FakeApi:
    current: int
    fail: bool = False

    def round_current(self) -> dict:
        if self.fail:
            raise ApiError(503, "unavailable", "down")
        return {"round_id": self.current}


@dataclass
class FakeSync:
    state: Path
    api: FakeApi
    #: Rounds whose data the API serves (models and clips), and void ones.
    served: set[int] = field(default_factory=set)
    void: set[int] = field(default_factory=set)
    fetched: list[int] = field(default_factory=list)

    @property
    def commitments(self) -> CommitmentLog:
        return CommitmentLog(self.state / "eval-commitments.json")

    def fetch_round(self, round_id: int) -> dict:
        self.fetched.append(round_id)
        files = RoundFiles(self.state, round_id)
        if round_id in self.void:
            return files.update(void=True)
        if round_id in self.served:
            return files.update(models="t", eval="t")
        raise ApiError(404, "gone", "no such round")


@dataclass
class FakeEvaluate:
    winners: dict[int, str | None] = field(default_factory=dict)
    failing: set[int] = field(default_factory=set)
    burn_rate: float = 0.25
    calls: list[int] = field(default_factory=list)
    #: Models per round: heartbeat is called before each, after ``between()``.
    models: int = 0
    between: object = None

    def __call__(self, files: RoundFiles, heartbeat=None) -> RoundResult:
        self.calls.append(files.round_id)
        for _ in range(self.models):
            if self.between:
                self.between()
            if heartbeat:
                heartbeat()
        if files.round_id in self.failing:
            raise EvaluationError("MetricX is not the pinned files")
        void = bool(files.status().get("void"))
        return RoundResult(files.round_id, void, None if void else self.winners.get(files.round_id),
                           [], "2026-12-03T00:00:00Z", 1.0, {}, burn_rate=self.burn_rate)


@dataclass
class FakeChain:
    neurons: list[NeuronView]
    owner: str = "owner"
    height: int = 1000
    answer: tuple[bool, str] = (True, "weights set")
    sets: list[dict[int, float]] = field(default_factory=list)

    def block(self) -> int:
        return self.height

    def metagraph(self) -> MetagraphView:
        return MetagraphView(netuid=1, block=self.height, owner_hotkey=self.owner,
                             neurons=list(self.neurons))

    def set_weights(self, uids, weights):
        if self.answer[0]:
            self.sets.append(dict(zip(uids, weights, strict=True)))
        return self.answer


NEURONS = [NeuronView(0, "owner"), NeuronView(1, "alice"), NeuronView(2, "bob")]


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make(tmp_path, *, current=6, served=(5,), void=(), winners=None, failing=(),
         neurons=NEURONS, catch_up=7, interval=300, reference=False):
    api = FakeApi(current)
    sync = FakeSync(tmp_path, api, served=set(served), void=set(void))
    evaluate = FakeEvaluate(winners=dict(winners or {}), failing=set(failing))
    chain = FakeChain(list(neurons))
    clock = Clock()
    validator = Validator(sync=sync, chain=chain, evaluate=evaluate, catch_up=catch_up,
                          retry_seconds=600, weights_interval=interval, clock=clock,
                          publish=(lambda round_id, summary: {"version": 1}) if reference else None)
    return validator, sync, evaluate, chain, clock


def write_result(state: Path, round_id: int, winner: str | None, *, void=False,
                 burn_rate=0.25) -> None:
    from signet.evaluation.round import write_result as write

    files = RoundFiles(state, round_id)
    files.update(models="t", eval="t")
    write(files, RoundResult(round_id, void, winner, [], "x", 0.0, {}, burn_rate=burn_rate))


# ------------------------------------------------------------------- scoring


class TestWhichRoundsAreScored:
    def test_a_fresh_validator_starts_at_the_newest_closed_round(self, tmp_path):
        validator, sync, evaluate, _, _ = make(tmp_path, current=6, served={2, 3, 4, 5},
                                               winners={5: "alice"})
        validator.tick()
        assert sync.fetched == [5]
        assert evaluate.calls == [5]
        assert (RoundFiles(tmp_path, 5).dir / "result.json").is_file()

    def test_after_downtime_only_the_newest_round_is_scored(self, tmp_path):
        write_result(tmp_path, 3, "alice")
        validator, sync, evaluate, chain, _ = make(tmp_path, current=8, served={4, 5, 6, 7},
                                                   winners={7: "bob"})
        validator.tick()
        assert sync.fetched == [6, 7]
        assert evaluate.calls == [7]
        assert chain.sets == [{2: 0.75, 0: 0.25}]

    def test_the_reference_validator_scores_every_missed_round_oldest_first(self, tmp_path):
        write_result(tmp_path, 3, "alice")
        validator, sync, evaluate, _, _ = make(tmp_path, current=8, served={4, 5, 6, 7},
                                               reference=True)
        validator.tick()
        assert sync.fetched == [4, 5, 6, 7]
        assert evaluate.calls == [4, 5, 6, 7]

    def test_catch_up_is_bounded(self, tmp_path):
        write_result(tmp_path, 1, "alice")
        validator, sync, evaluate, _, _ = make(tmp_path, current=21, served=set(range(2, 21)),
                                               catch_up=3, reference=True)
        validator.tick()
        assert sync.fetched == [18, 19, 20]
        assert evaluate.calls == [18, 19, 20]

    def test_a_round_the_api_no_longer_serves_is_skipped(self, tmp_path):
        write_result(tmp_path, 3, "alice")
        validator, _, evaluate, _, _ = make(tmp_path, current=7, served={5, 6}, reference=True)
        validator.tick()
        assert evaluate.calls == [5, 6]

    def test_a_scored_round_is_not_scored_again(self, tmp_path):
        validator, _, evaluate, _, _ = make(tmp_path, served={5}, winners={5: "alice"})
        validator.tick()
        validator.tick()
        assert evaluate.calls == [5]

    def test_a_void_round_is_recorded_and_not_retried(self, tmp_path):
        validator, _, evaluate, _, _ = make(tmp_path, served=set(), void={5})
        validator.tick()
        validator.tick()
        assert evaluate.calls == [5]
        assert round_ids(tmp_path) == [5]

    def test_a_failed_round_waits_for_the_retry_period(self, tmp_path):
        validator, _, evaluate, _, clock = make(tmp_path, served={5}, failing={5})
        validator.tick()
        validator.tick()
        assert evaluate.calls == [5]
        clock.now = 601
        validator.tick()
        assert evaluate.calls == [5, 5]

    def test_a_failure_does_not_stop_later_rounds(self, tmp_path):
        """Past winners come from the API, so each round stands on its own."""
        write_result(tmp_path, 3, "alice")
        validator, _, evaluate, chain, _ = make(tmp_path, current=7, served={4, 5, 6},
                                                failing={4}, winners={6: "bob"}, reference=True)
        validator.tick()
        assert evaluate.calls == [4, 5, 6]
        assert chain.sets == [{2: 0.75, 0: 0.25}]

    def test_a_failed_newest_round_is_retried_and_older_ones_are_not_scored(self, tmp_path):
        write_result(tmp_path, 4, "alice")
        validator, _, evaluate, chain, clock = make(tmp_path, current=7, served={5, 6},
                                                    failing={6})
        validator.tick()
        assert evaluate.calls == [6] and chain.sets == []        # abstains
        clock.now = 601
        evaluate.failing.clear()
        validator.tick()
        assert evaluate.calls == [6, 6] and chain.sets == [{0: 1.0}]

    def test_a_round_that_keeps_failing_is_passed_by_the_next_one(self, tmp_path):
        write_result(tmp_path, 4, "alice")
        validator, sync, evaluate, chain, _ = make(tmp_path, current=6, served={5}, failing={5})
        validator.tick()
        assert chain.sets == []
        sync.api.current, sync.served = 7, {5, 6}
        evaluate.winners[6] = "bob"
        validator.tick()
        assert evaluate.calls == [5, 6]
        assert chain.sets == [{2: 0.75, 0: 0.25}] and validator.failed == {}

    def test_an_unexpected_crash_is_contained(self, tmp_path):
        validator, _, evaluate, chain, _ = make(tmp_path, served={5})

        def crash(files):
            raise RuntimeError("CUDA error: an illegal memory access")

        validator.evaluate = crash
        validator.tick()                     # does not raise
        assert validator.failed and chain.sets == []

    def test_an_unreachable_api_still_sets_weights_from_results(self, tmp_path):
        write_result(tmp_path, 4, "alice")
        validator, sync, _, chain, _ = make(tmp_path)
        sync.api.fail = True
        validator.tick()
        assert chain.sets == [{1: 0.75, 0: 0.25}]


# ------------------------------------------------------------------- weights


class TestWeights:
    def test_the_winner_and_the_burn_uid_share_the_weight(self, tmp_path):
        validator, _, _, chain, _ = make(tmp_path, served={5}, winners={5: "bob"})
        validator.tick()
        assert chain.sets == [{2: 0.75, 0: 0.25}]

    def test_no_winner_sends_everything_to_the_burn_uid(self, tmp_path):
        validator, _, _, chain, _ = make(tmp_path, served={5}, winners={5: None})
        validator.tick()
        assert chain.sets == [{0: 1.0}]

    def test_a_deregistered_winner_is_paid_nothing(self, tmp_path):
        validator, _, _, chain, _ = make(tmp_path, served={5}, winners={5: "carol"})
        validator.tick()
        assert chain.sets == [{0: 1.0}]

    def test_unchanged_weights_wait_for_the_interval(self, tmp_path):
        validator, _, _, chain, _ = make(tmp_path, served={5}, winners={5: "alice"}, interval=300)
        validator.tick()
        chain.height += 299
        validator.tick()
        assert len(chain.sets) == 1
        chain.height += 1
        validator.tick()
        assert len(chain.sets) == 2

    def test_a_new_result_is_set_at_once(self, tmp_path):
        validator, sync, evaluate, chain, _ = make(tmp_path, served={5}, winners={5: "alice"})
        validator.tick()
        sync.api.current, sync.served = 7, {6}
        evaluate.winners[6] = "bob"
        chain.height += 10
        validator.tick()
        assert chain.sets == [{1: 0.75, 0: 0.25}, {2: 0.75, 0: 0.25}]

    def test_a_void_round_keeps_the_previous_weights(self, tmp_path):
        validator, sync, _, chain, _ = make(tmp_path, served={5}, winners={5: "alice"})
        validator.tick()
        sync.api.current, sync.void = 7, {6}
        chain.height += 10
        validator.tick()
        assert chain.sets == [{1: 0.75, 0: 0.25}]
        assert newest_decision(tmp_path) == Decision(5, "alice", 0.25)

    def test_no_result_yet_sets_nothing(self, tmp_path):
        validator, _, _, chain, _ = make(tmp_path, served=set())
        validator.tick()
        assert chain.sets == []

    def test_a_round_this_validator_cannot_evaluate_stops_weights(self, tmp_path):
        """Re-setting the previous round's winner would pay someone the rest of
        the network has replaced."""
        write_result(tmp_path, 4, "alice")
        validator, _, _, chain, clock = make(tmp_path, served={5}, failing={5})
        validator.tick()
        assert chain.sets == []
        validator.evaluate.failing.clear()
        clock.now = 601
        validator.tick()
        assert chain.sets == [{0: 1.0}]          # round 5 decided, no winner given

    def test_waiting_for_the_newest_round_keeps_the_previous_weights(self, tmp_path):
        """Between close and release the newest round has models but no clips."""
        write_result(tmp_path, 4, "alice")
        validator, _, _, chain, _ = make(tmp_path, served=set())
        RoundFiles(tmp_path, 5).update(models="t")
        validator.tick()
        assert chain.sets == [{1: 0.75, 0: 0.25}]

    def test_the_burn_never_goes_to_a_uid_the_owner_does_not_hold(self, tmp_path):
        squatted = [NeuronView(0, "squatter"), NeuronView(1, "alice"), NeuronView(3, "owner")]
        validator, _, _, chain, _ = make(tmp_path, served={5}, winners={5: "alice"},
                                         neurons=squatted)
        validator.tick()
        assert chain.sets == []

    def test_a_full_payout_needs_no_owner_check(self, tmp_path):
        squatted = [NeuronView(0, "squatter"), NeuronView(1, "alice")]
        validator, _, evaluate, chain, _ = make(tmp_path, served={5}, winners={5: "alice"},
                                                neurons=squatted)
        evaluate.burn_rate = 0.0
        validator.tick()
        assert chain.sets == [{1: 1.0}]

    def test_rate_limited_weights_are_tried_again_next_pass(self, tmp_path):
        validator, _, _, chain, _ = make(tmp_path, served={5}, winners={5: "alice"})
        chain.answer = (False, "rate limited")
        validator.tick()
        assert validator.last_set is None
        chain.answer = (True, "weights set")
        validator.tick()
        assert chain.sets == [{1: 0.75, 0: 0.25}]

    def test_a_stale_decision_sets_nothing(self, tmp_path):
        """Rounds 4 and 5 were scored by the network but never synced here."""
        write_result(tmp_path, 3, "alice")
        validator, _, _, chain, _ = make(tmp_path, current=7, served=set())
        validator.tick()
        assert chain.sets == []

    def test_void_rounds_in_between_are_not_missed(self, tmp_path):
        write_result(tmp_path, 3, "alice")
        validator, _, _, chain, _ = make(tmp_path, current=7, served=set(), void={5, 6})
        RoundFiles(tmp_path, 4).update(void=True)
        validator.tick()
        assert chain.sets == [{1: 0.75, 0: 0.25}]

    def test_a_long_evaluation_keeps_the_weights_alive(self, tmp_path):
        validator, sync, evaluate, chain, _ = make(tmp_path, served={5}, winners={5: "alice"},
                                                   interval=300)
        validator.tick()                                   # round 5 set at 1000
        sync.api.current, sync.served = 7, {6}
        evaluate.models, evaluate.winners[6] = 3, "bob"

        def an_hour():
            chain.height += 300

        evaluate.between = an_hour
        validator.tick()
        assert chain.sets == [{1: 0.75, 0: 0.25}] * 4 + [{2: 0.75, 0: 0.25}]

    def test_an_unreachable_chain_is_survived(self, tmp_path):
        validator, _, _, chain, _ = make(tmp_path, served={5}, winners={5: "alice"})

        def down():
            raise ConnectionError("websocket closed")

        chain.block = down
        validator.tick()                       # does not raise
        assert chain.sets == []


def test_the_burn_uid_is_the_constant():
    assert C.BURN_UID == 0


@pytest.mark.parametrize("argv", [["--help"]])
def test_help_runs_without_the_chain_or_a_gpu(argv, capsys):
    from neurons import validator

    with pytest.raises(SystemExit) as raised:
        validator.main(argv)
    assert raised.value.code == 0
    assert "--catch-up" in capsys.readouterr().out


# ------------------------------------------------------------ publishing, copying

from neurons.validator import PUBLISHED_FILE, Copier  # noqa: E402
from signet.common import chain as sdk  # noqa: E402
from signet.evaldata import decision as D  # noqa: E402

API_KEY = sdk.keypair_from_secret("//Signet-Test-API")


def scored_result(state: Path, round_id: int, winner: str, others=("bob",), burn_rate=0.25):
    from signet.evaluation.round import ModelEntry
    from signet.evaluation.round import write_result as write

    files = RoundFiles(state, round_id)
    files.update(models="t", eval="t")
    entries = [ModelEntry(winner, "c", "arch", "aa" * 32, "t", score=40.0,
                          clips=[{"index": 0, "output": "a private translation"}])]
    entries += [ModelEntry(h, "c", "arch", "bb" * 32, "t", status="out", reason="timeout: 130s")
                for h in others]
    write(files, RoundResult(round_id, False, winner, entries, "x", 0.0, {"spec_version": 9},
                             burn_rate=burn_rate))


class TestPublishing:
    def test_each_result_is_published_once_and_again_when_it_changes(self, tmp_path):
        validator, *_ = make(tmp_path)
        posted = []
        validator.publish = lambda r, s: posted.append((r, s)) or {"version": len(posted)}
        scored_result(tmp_path, 4, "alice")
        scored_result(tmp_path, 5, "alice")
        validator.publish_results()
        assert [r for r, _ in posted] == [4, 5]
        summary = posted[1][1]
        assert D.check_summary(summary) is summary
        assert (summary["winner"], summary["burn_rate"], summary["spec_version"]) == ("alice", 0.25, 9)
        assert "a private translation" not in repr(summary)
        assert (RoundFiles(tmp_path, 5).dir / PUBLISHED_FILE).is_file()
        validator.publish_results()
        assert len(posted) == 2
        scored_result(tmp_path, 5, "bob", others=("alice",))     # rescored
        validator.publish_results()
        assert [r for r, _ in posted] == [4, 5, 5] and posted[2][1]["winner"] == "bob"

    def test_void_rounds_are_not_published(self, tmp_path):
        validator, *_ = make(tmp_path)
        posted = []
        validator.publish = lambda r, s: posted.append(r) or {"version": 1}
        write_result(tmp_path, 5, None, void=True)
        validator.publish_results()
        assert posted == []

    def test_a_failed_publish_is_retried_later(self, tmp_path):
        validator, _, _, _, clock = make(tmp_path)
        calls = []

        def down(round_id, summary):
            calls.append(round_id)
            raise ApiError(503, "unavailable", "down")

        validator.publish = down
        scored_result(tmp_path, 5, "alice")
        validator.publish_results()
        validator.publish_results()
        assert calls == [5]
        clock.now += 601
        validator.publish = lambda r, s: calls.append(r) or {"version": 1}
        validator.publish_results()
        assert calls == [5, 5] and not validator.publish_failed


@dataclass
class DecisionApi:
    docs: list = field(default_factory=list)
    current: int = 6
    down: bool = False

    def latest_decision(self) -> dict:
        if self.down:
            raise ApiError(503, "unavailable", "down")
        if not self.docs:
            raise ApiError(404, "no_decision", "nothing yet")
        return self.docs[-1]

    def round_current(self) -> dict:
        return {"round_id": self.current}


def decision(round_id=5, version=1, winner="alice", burn_rate=0.25, key=API_KEY) -> dict:
    summary = {"format": D.SUMMARY_FORMAT, "round_id": round_id, "winner": winner,
               "burn_rate": burn_rate, "spec_version": 9, "result_sha256": "ab" * 32,
               "models": [{"hotkey": "alice", "status": "scored", "reason": "", "score": 40.0,
                           "content_sha256": None},
                          {"hotkey": "bob", "status": "scored", "reason": "", "score": 39.0,
                           "content_sha256": None}]}
    body = {"format": D.DECISION_FORMAT, "round_id": round_id, "version": version,
            "published_by": "ref", "published_at": "2027-01-06T03:00:00Z", "summary": summary}
    return {"decision": body, "signature": D.sign_decision(body, key), "signer": key.ss58_address}


def copier(api, chain=None):
    chain = chain or FakeChain(list(NEURONS))
    return Copier(api=api, chain=chain, api_hotkey=API_KEY.ss58_address, weights_interval=300), chain


class TestCopier:
    def test_it_sets_the_published_winner_and_the_burn(self, tmp_path):
        c, chain = copier(DecisionApi([decision()]))
        c.tick()
        assert chain.sets == [{0: 0.25, 1: 0.75}]

    def test_nothing_is_set_before_any_decision(self, tmp_path):
        c, chain = copier(DecisionApi())
        c.tick()
        assert chain.sets == []

    def test_a_decision_not_signed_by_the_pinned_api_hotkey_is_refused(self, tmp_path):
        other = sdk.keypair_from_secret("//Signet-Test-Impostor")
        c, chain = copier(DecisionApi([decision(key=other)]))
        c.tick()
        assert chain.sets == []

    def test_a_new_version_is_set_at_once_and_an_unchanged_one_every_interval(self, tmp_path):
        api = DecisionApi([decision()])
        c, chain = copier(api)
        c.tick()
        c.tick()
        assert len(chain.sets) == 1
        api.docs.append(decision(version=2, winner="bob"))
        c.tick()
        assert chain.sets[-1] == {0: 0.25, 2: 0.75}
        chain.height += 300
        c.tick()
        assert len(chain.sets) == 3

    def test_with_the_api_down_the_last_verified_decision_keeps_being_set(self, tmp_path):
        api = DecisionApi([decision()])
        c, chain = copier(api)
        c.tick()
        api.down = True
        chain.height += 300
        c.tick()
        assert chain.sets == [{0: 0.25, 1: 0.75}] * 2

    def test_the_burn_never_goes_to_a_uid_that_is_not_the_owner(self, tmp_path):
        chain = FakeChain([NeuronView(0, "someone"), NeuronView(1, "alice")])
        c, chain = copier(DecisionApi([decision()]), chain)
        c.tick()
        assert chain.sets == []


class TestRobustness:
    def test_a_malformed_api_answer_does_not_end_the_pass(self, tmp_path):
        write_result(tmp_path, 4, "alice")
        validator, sync, _, chain, _ = make(tmp_path)
        sync.api.round_current = lambda: {"no": "round id"}     # KeyError in sync
        validator.tick()
        assert chain.sets == [{1: 0.75, 0: 0.25}]

    def test_the_loop_outlives_a_failing_pass(self, tmp_path):
        validator, _, _, _, _ = make(tmp_path)
        passes = []

        def boom():
            passes.append(1)
            raise MemoryError("a pass that fails in a way nobody foresaw")

        validator.tick = boom
        validator.run(poll_seconds=0, sleep=lambda s: None, stop=lambda: len(passes) >= 3)
        assert len(passes) == 3

    def test_a_corrupt_result_is_moved_aside_and_the_round_scored_again(self, tmp_path):
        validator, _, evaluate, chain, _ = make(tmp_path, served={5}, winners={5: "alice"})
        validator.tick()
        path = RoundFiles(tmp_path, 5).dir / "result.json"
        path.write_text('{"round_id": 5, "winn')               # torn by a crash
        validator.tick()
        assert evaluate.calls == [5, 5]
        assert [p.name for p in path.parent.glob("result.json.unreadable-*")]
        assert newest_decision(tmp_path) == Decision(5, "alice", 0.25)

    def test_older_rounds_bulk_files_are_deleted(self, tmp_path):
        validator, sync, evaluate, _, _ = make(tmp_path, served={5}, winners={5: "alice"})
        old = RoundFiles(tmp_path, 5)
        (old.dir / "models").mkdir(parents=True)
        (old.dir / "models" / "alice.safetensors").write_bytes(b"x")
        (old.dir / "bundle.tar").write_bytes(b"x")
        validator.tick()
        assert (old.dir / "models").exists()                    # the newest result keeps its files
        sync.api.current, sync.served = 7, {6}
        validator.tick()
        assert not (old.dir / "models").exists() and not (old.dir / "bundle.tar").exists()
        assert (old.dir / "result.json").is_file()
        assert not old.status().get("models"), "a pruned round reads as not synced"
