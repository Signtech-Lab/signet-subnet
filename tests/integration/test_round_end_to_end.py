"""End-to-end round, with the container replaced by a stub.

Everything else is real: a real corpus draw, a real manifest, real gate
evaluation, real metric computation over real strings, real derangement, real
composite, real emission weights. Only the container execution and the
reference-keypoint extraction are stubbed, because those need Docker and
MediaPipe respectively.

The point is to catch the failures that unit tests structurally cannot: a stage
that is never wired to the one before it, a directory nothing populates, a
verdict that is computed and then dropped.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from signet.common import constants as C
from signet.common.schemas import Manifest
from signet.holdout.corpus import Clip, Corpus
from signet.scoring.emissions import compute_emissions
from signet.validator.executor import parse_predictions
from signet.validator.round import RoundRunner, score_predictions

pytestmark = pytest.mark.integration

REFERENCES = [
    "You want to look at the age of your horse.",
    "So the next thing we are going to do is a little warm up.",
    "My name is Gene and I am a flight instructor.",
    "Let the wrist do all the leading.",
    "And that is how you make a basic knot.",
]


def build_corpus(n_sources: int = 30, per_source: int = 15) -> Corpus:
    clips = []
    for slice_name in C.SLICE_SIZES:
        for s in range(n_sources):
            for i in range(per_source):
                clips.append(
                    Clip(
                        clip_id=f"{slice_name}_{s:03d}_{i:02d}",
                        slice_name=slice_name,
                        source_id=f"{slice_name}_src_{s:03d}",
                        duration_seconds=7.0,
                        signer_id=f"signer_{s % 12:02d}",
                        reference=REFERENCES[(s * per_source + i) % len(REFERENCES)],
                    )
                )
    return Corpus(clips)


def manifest_for(hotkey: str) -> Manifest:
    return Manifest.parse(
        {
            "schema_version": C.MANIFEST_SCHEMA_VERSION,
            "hotkey": hotkey,
            "model": {
                "provider": "r2",
                "repo": f"{hotkey}/signet-model",
                "revision": "v1",
                "files_sha256": {
                    "model.safetensors": "9c" * 32,
                    "signet_model.py": "7d" * 32,
                },
                "entry": "signet_model:Model",
                "runtime": C.DEFAULT_RUNTIME,
            },
            "declaration": {
                "total_parameters": 610_000_000,
                "trainable_parameters": 610_000_000,
                "architecture_family": "pose-encoder+mt5",
                "base_model_provenance": "google/mt5-base",
                "precision": "bf16",
            },
            "declared_seed": 42,
        }
    )


def write_predictions(path: Path, draw, style: str) -> None:
    """Emit a container-shaped JSONL file for a given behaviour."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for clip in draw.all_clips():
            if style == "perfect":
                text = clip.reference
            elif style == "bluffer":
                # Fluent, in-register, unrelated to this clip. This is what the
                # grounding ratio exists to catch, and no translation metric
                # distinguishes it on its own.
                text = "So the next thing you are going to want to do is a little bit of that."
            elif style == "empty":
                text = ""
            else:
                raise ValueError(style)
            fh.write(
                json.dumps({"clip_id": clip.clip_id, "translation": text})
                + "\n"
            )


class TestPipelineWiring:
    """Stages must actually connect to each other."""

    def test_draw_produces_a_full_round(self):
        draw = build_corpus().draw(round_id=1, today=date(2026, 8, 6))
        assert len(draw.all_clips()) == C.CLIPS_PER_ROUND
        assert draw.total_video_seconds() == pytest.approx(C.CLIPS_PER_ROUND * 7.0)

    def test_output_parses_and_covers_every_clip(self, tmp_path):
        draw = build_corpus().draw(round_id=1, today=date(2026, 8, 6))
        out = tmp_path / "predictions.jsonl"
        write_predictions(out, draw, "perfect")

        expected = [c.clip_id for c in draw.all_clips()]
        predictions, verdicts = parse_predictions(out, expected)

        assert len(predictions) == C.CLIPS_PER_ROUND
        assert all(v.passed for v in verdicts), [v for v in verdicts if not v.passed]

    def test_missing_clip_fails_coverage(self, tmp_path):
        draw = build_corpus().draw(round_id=1, today=date(2026, 8, 6))
        out = tmp_path / "predictions.jsonl"
        write_predictions(out, draw, "perfect")
        lines = out.read_text().splitlines()
        out.write_text("\n".join(lines[:-1]))

        expected = [c.clip_id for c in draw.all_clips()]
        _, verdicts = parse_predictions(out, expected)
        failed = [v for v in verdicts if not v.passed]
        assert [v.code for v in failed] == ["R12"]


class TestScoringOverRealText:
    """Metrics over real strings, not synthetic numbers."""

    def test_perfect_submission_scores_and_is_grounded(self, tmp_path):
        draw = build_corpus().draw(round_id=1, today=date(2026, 8, 6))
        out = tmp_path / "p.jsonl"
        write_predictions(out, draw, "perfect")
        predictions, _ = parse_predictions(out, [c.clip_id for c in draw.all_clips()])

        slices = score_predictions(predictions, draw, round_id=1, with_bleurt=False)
        canary = slices[C.CANARY_SLICE]
        assert canary.chrf > 90.0
        # Against deranged references it must score far lower, or the corpus is
        # too repetitive for the gate to mean anything.
        assert canary.chrf_deranged < canary.chrf
        assert canary.chrf / max(canary.chrf_deranged, 1e-6) >= C.MIN_CANARY_GROUNDING_RATIO

    def test_bluffer_is_caught_by_grounding_not_by_metrics(self, tmp_path):
        draw = build_corpus().draw(round_id=1, today=date(2026, 8, 6))
        out = tmp_path / "p.jsonl"
        write_predictions(out, draw, "bluffer")
        predictions, _ = parse_predictions(out, [c.clip_id for c in draw.all_clips()])

        slices = score_predictions(predictions, draw, round_id=1, with_bleurt=False)
        canary = slices[C.CANARY_SLICE]
        ratio = canary.chrf / max(canary.chrf_deranged, 1e-6)
        # The whole point: it scores *something* on chrF, and the ratio is ~1.
        assert canary.chrf > 0.0
        assert ratio < C.MIN_CANARY_GROUNDING_RATIO


class TestEmissionsArithmetic:
    def test_weights_are_bounded_and_burn_the_remainder(self):
        from tests.unit.test_scoring import make_score

        scores = [make_score(f"hk{i}", 0.6 - i * 0.05, 0.5 - i * 0.05) for i in range(3)]
        weights = compute_emissions(scores)
        assert all(0.0 <= w <= 1.0 for w in weights.values())
        assert sum(weights.values()) <= 1.0 + 1e-9


class TestRoundRunnerWiring:
    """The runner must stage what it promises to stage."""

    def test_clips_are_staged_before_execution(self, tmp_path):
        """A round must copy the drawn clips somewhere the container can mount.

        Without this the container is handed an empty or non-existent directory
        and every submission fails clip coverage for a reason no miner caused.
        """
        corpus = build_corpus()
        draw = corpus.draw(round_id=1, today=date(2026, 8, 6))

        clips_root = tmp_path / "corpus"
        clips_root.mkdir()
        for clip in draw.all_clips():
            (clips_root / f"{clip.clip_id}.mp4").write_bytes(b"stub")

        runner = RoundRunner(
            corpus=corpus, executor=None, workdir=tmp_path / "state",
            clips_root=clips_root, with_bleurt=False,
        )
        staged = runner.stage_clips(round_id=1, draw=draw)
        assert staged.is_dir()
        assert len(list(staged.glob("*.mp4"))) == C.CLIPS_PER_ROUND

    def test_determinism_fixture_is_built_from_the_round(self, tmp_path):
        corpus = build_corpus()
        draw = corpus.draw(round_id=1, today=date(2026, 8, 6))

        clips_root = tmp_path / "corpus"
        clips_root.mkdir()
        for clip in draw.all_clips():
            (clips_root / f"{clip.clip_id}.mp4").write_bytes(b"stub")

        runner = RoundRunner(
            corpus=corpus, executor=None, workdir=tmp_path / "state",
            clips_root=clips_root, with_bleurt=False,
        )
        runner.stage_clips(round_id=1, draw=draw)
        fixture = runner.stage_fixture(round_id=1, draw=draw)
        assert fixture.is_dir()
        assert len(list(fixture.glob("*.mp4"))) == C.DETERMINISM_FIXTURE_CLIPS
