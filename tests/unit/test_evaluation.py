"""Round evaluation: the clip gates, the clip and model scores, the winner and the weights."""

from __future__ import annotations

import pytest

from signet.common import constants as C
from signet.evaluation import scores, text, winner
from signet.evaluation.metricx import MetricXError, check_pins, directory_hashes, metricx_input
from signet.evaluation.winner import Candidate


class TestText:
    def test_clean_normalises_unicode_and_whitespace(self):
        assert text.clean("  Ｈｅｌｌｏ,\tthe\nworld​!  ") == "Hello, the world !"

    def test_truncation_never_splits_a_character(self):
        assert text.truncate_utf8("héllo", 2) == "h"
        assert text.truncate_utf8("héllo", 3) == "hé"
        assert text.truncate_utf8("short", 384) == "short"

    @pytest.mark.parametrize("hyp, ref, reason", [
        ("", "a b c", text.EMPTY),
        ("one two", "w " * 10, text.TOO_SHORT),
        (" ".join(f"w{i}" for i in range(15)), "a b c", text.TOO_LONG),   # 15 > 3 * 3 + 5
        ("I like it I like it I like it", "I like it a lot really", text.REPETITIVE),
        ("I really like this a lot", "I like it a lot really", None),
        (" ".join(f"w{i}" for i in range(14)), "a b c", None),            # the most allowed
        ("one", "a b c", None),                               # 1 >= 0.3 * 3
    ])
    def test_clip_gates(self, hyp, ref, reason):
        assert text.clip_gate(text.clean(hyp), text.clean(ref)) == reason

    @pytest.mark.parametrize("hyp", [
        "a man paints reference: a man paints source:",
        "the CANDIDATE : is good",
        "she cooks xreference: rice",
        "Ｒｅｆｅｒｅｎｃｅ： a fence",              # full width, NFKC folds it
    ])
    def test_metricx_labels_in_an_output_score_zero(self, hyp):
        ref = "a man paints the old fence red today"
        assert text.clip_gate(text.clean(hyp), text.clean(ref)) == text.METRIC_LABELS

    def test_the_words_alone_are_not_labels(self):
        assert not text.has_metric_labels("the source of the river is a good reference")

    def test_text_that_is_not_valid_unicode_does_not_crash(self):
        assert text.truncate_utf8("hello \udcff world", 384) == "hello ? world"

    def test_characters_unassigned_in_some_unicode_versions_are_kept(self):
        # U+0378 is unassigned today; a character in its place in a later
        # version must read the same on every validator's Python.
        assert text.clean("a\u0378b") == "a\u0378b"
        assert text.clean("a\ue000b") == "a b"            # private use

    def test_a_phrase_twice_is_not_a_loop(self):
        assert not text.has_loop("I like it and I like it")
        assert text.has_loop("i LIKE it I like IT i like it")


class TestScores:
    def test_the_clip_score_formula(self):
        assert scores.clip_score(0.0, 100.0) == pytest.approx(100.0)
        assert scores.clip_score(25.0, 0.0) == pytest.approx(0.0)
        # 0.7 * 4 * (25 - 10) + 0.3 * 40
        assert scores.clip_score(10.0, 40.0) == pytest.approx(54.0)

    def test_the_metrics_are_clamped_to_their_ranges(self):
        assert scores.clip_score(-3.0, 120.0) == scores.clip_score(0.0, 100.0)
        assert scores.clip_score(30.0, -1.0) == 0.0

    def test_a_model_score_is_the_rounded_mean_with_failed_clips_as_zero(self):
        assert scores.model_score([50.0, 0.0, 25.5]) == 25.17
        assert scores.model_score([]) == 0.0

    def test_chrf_is_sacrebleus_with_the_pinned_settings(self):
        import sacrebleu

        assert scores.chrf("the cat sat", "the cat sat") == pytest.approx(100.0)
        expected = sacrebleu.sentence_chrf("a cat sat", ["the cat sat"]).score
        assert scores.chrf("a cat sat", "the cat sat") == pytest.approx(expected)

    def test_metrics_round_to_the_published_places(self):
        assert scores.round_metric(3.14159) == 3.14

    def test_distractors_are_the_next_clips_with_a_different_reference(self):
        refs = ["a", "b", "A", "c", "b", "d"]
        assert scores.distractors(refs, 2) == [[1, 3], [2, 3], [3, 4], [4, 5], [5, 0], [0, 1]]
        assert scores.distractors(refs, 0) == [[]] * 6
        # Fewer distinct references than asked for: as many as there are.
        assert scores.distractors(["x", "y", "X"], 5) == [[1], [2], [1]]
        assert scores.distractors(["x"], 3) == [[]]


class TestModelGate:
    def test_the_same_output_on_too_many_clips_is_out(self):
        assert winner.same_output_gate(["Hello"] * 4 + ["a", "b"]) is None
        reason = winner.same_output_gate(["Hello", "hello ", "HELLO", "hello", "Hello", "x"])
        assert reason.startswith(winner.SAME_OUTPUT)

    def test_empty_outputs_count_as_the_same_output(self):
        assert winner.same_output_gate([""] * 5 + ["a"]).startswith(winner.SAME_OUTPUT)


class TestWinner:
    def test_the_highest_score_wins(self):
        best = winner.pick_winner([Candidate("a", "2027-01-05T10:00:00Z", 40.0),
                                   Candidate("b", "2027-01-05T11:00:00Z", 41.0)])
        assert best.hotkey == "b"

    def test_a_tie_within_epsilon_goes_to_the_earliest_receipt(self):
        early, late = "2027-01-05T10:00:00.000Z", "2027-01-05T10:00:00.001Z"
        best = winner.pick_winner([Candidate("late", late, 41.0),
                                   Candidate("early", early, 41.0 - C.TIE_EPSILON)])
        assert best.hotkey == "early"
        best = winner.pick_winner([Candidate("late", late, 41.0),
                                   Candidate("early", early, 41.0 - C.TIE_EPSILON - 0.01)])
        assert best.hotkey == "late"

    def test_same_time_falls_back_to_hotkey_and_a_missing_time_sorts_last(self):
        t = "2027-01-05T10:00:00Z"
        assert winner.pick_winner([Candidate("b", t, 5.0), Candidate("a", t, 5.0)]).hotkey == "a"
        assert winner.pick_winner([Candidate("a", None, 5.0), Candidate("b", t, 5.0)]).hotkey == "b"

    def test_nothing_at_or_below_the_minimum_wins(self):
        assert winner.pick_winner([Candidate("a", None, C.MIN_WINNING_SCORE)]) is None
        assert winner.pick_winner([]) is None


class TestWeights:
    def test_the_winner_and_the_burn_share_the_weight(self):
        assert winner.weight_vector("w", {"w": 7}, burn_rate=0.3, burn_uid=0) == \
            pytest.approx({7: 0.7, 0: 0.3})
        assert winner.weight_vector("w", {"w": 7}, burn_rate=0.0, burn_uid=0) == {7: 1.0}

    def test_no_winner_or_a_deregistered_one_sends_everything_to_the_burn(self):
        assert winner.weight_vector(None, {"w": 7}, burn_rate=0.3, burn_uid=0) == {0: 1.0}
        assert winner.weight_vector("gone", {"w": 7}, burn_rate=0.3, burn_uid=0) == {0: 1.0}
        assert winner.weight_vector("w", {"w": 7}, burn_rate=1.0, burn_uid=0) == {0: 1.0}

    def test_the_defaults_come_from_the_constants(self, monkeypatch):
        monkeypatch.setattr(C, "BURN_RATE", 0.25)
        monkeypatch.setattr(C, "BURN_UID", 3)
        assert winner.weight_vector("w", {"w": 7}, burn_rate=C.BURN_RATE, burn_uid=C.BURN_UID) \
            == pytest.approx({7: 0.75, 3: 0.25})


class TestConstants:
    @pytest.mark.parametrize("name, value", [
        ("BURN_RATE", 1.5), ("BURN_RATE", -0.1), ("SCORE_W_CHRF", 0.5),
        ("EVAL_TIME_LIMIT_SECONDS", 0), ("METRICX_FILES_SHA256", {"model.safetensors": "abc"}),
    ])
    def test_bad_values_are_refused_at_import(self, monkeypatch, name, value):
        monkeypatch.setattr(C, name, value)
        with pytest.raises(ValueError):
            C._validate()

    def test_the_shipped_values_pass(self):
        C._validate()
        assert C.EVAL_TIME_LIMIT_SECONDS == 120


class TestMetricXPins:
    def test_the_input_is_built_as_googles_with_no_source(self):
        assert metricx_input("hi there", "hello there") == \
            "source:  candidate: hi there reference: hello there"

    @pytest.fixture
    def directory(self, tmp_path):
        for name, body in [("model.safetensors", b"weights"), ("config.json", b"{}"),
                           ("tokenizer.json", b"{}")]:
            (tmp_path / name).write_bytes(body)
        return tmp_path

    def test_exactly_the_pinned_files_pass(self, directory):
        check_pins(directory, directory_hashes(directory))

    def test_unpinned_is_refused(self, directory):
        with pytest.raises(MetricXError, match="not pinned"):
            check_pins(directory, {})

    def test_any_changed_missing_or_extra_file_is_refused(self, directory):
        pins = directory_hashes(directory)
        with pytest.raises(MetricXError, match="pins"):
            check_pins(directory, {**pins, "config.json": "0" * 64})
        (directory / "added_tokens.json").write_text("{}")
        with pytest.raises(MetricXError, match="do not list"):
            check_pins(directory, pins)
        (directory / "added_tokens.json").unlink()
        (directory / "tokenizer.json").unlink()
        with pytest.raises(MetricXError, match="lacks"):
            check_pins(directory, pins)
