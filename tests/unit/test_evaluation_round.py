"""Round evaluation end to end: weights checks, the time limit, scoring and the winner.

Models are small safetensors files for a made-up architecture; the runtime is a
fake whose translations are chosen per model; MetricX is a fake that scores a
pair by word overlap. Everything else is the real code.
"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from signet.common import constants as C
from signet.evaldata.bundle import Manifest, ManifestClip
from signet.evaldata.sync import RoundFiles
from signet.evaluation import inference
from signet.evaluation import round as R
from signet.evaluation import weights as W
from signet.evaluation.inference import Clip, ValidatorFault, run_model
from signet.evaluation.metricx import MetricXError
from signet.evaluation.policy import ScoringPolicy
from signet.submission.architecture import spec_from_layout
from signet.submission.safetensors import read_layout
from signet.submission.settings import SCORING_DEFAULTS, SettingsError

ARCH = "toy-arch"
SHAPES = {"a.weight": (4, 6), "b.bias": (5,)}
REFERENCES = ["the man walks to the store", "she paints the old fence red",
              "we cook rice for dinner tonight", "open the window please now",
              "my dog runs in the park", "they sell fresh bread every morning"]


# --------------------------------------------------------------------- files


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], dtype: str = "F32") -> Path:
    """A safetensors file; ``BF16`` keeps the top half of each float32."""
    header, blobs, offset = {}, [], 0
    for name in sorted(tensors):
        values = np.ascontiguousarray(tensors[name], dtype=np.float32)
        if dtype == "BF16":
            blob = (values.view(np.uint32) >> 16).astype("<u2").tobytes()
        else:
            blob = values.astype("<f4").tobytes()
        header[name] = {"dtype": dtype, "shape": list(values.shape),
                        "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))
    return path


def base_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {name: rng.normal(size=shape).astype(np.float32) for name, shape in SHAPES.items()}


def fine_tune(base: dict[str, np.ndarray], seed: int, scale: float = 0.05) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {k: v + scale * rng.normal(size=v.shape).astype(np.float32) for k, v in base.items()}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def spec(tmp_path):
    return spec_from_layout(ARCH, "toy", read_layout(write_safetensors(tmp_path / "g.st",
                                                                       base_tensors())))


# --------------------------------------------------------------------- weights


class TestWeightsScan:
    def test_bf16_and_f32_read_as_the_same_numbers(self, tmp_path):
        values = np.array([1.0, -2.5, 0.15625, 3.0e-3], dtype=np.float32)
        layout = read_layout(write_safetensors(tmp_path / "b.st", {"x": values}, "BF16"))
        mapped = W._Weights(tmp_path / "b.st", layout)
        bf16 = values.view(np.uint32) & np.uint32(0xFFFF0000)
        assert np.array_equal(mapped.chunk("x", 0, 4), bf16.view(np.float32).astype(np.float64))
        mapped.close()

    def test_nonfinite_and_mismatched_files_are_out(self, tmp_path, spec):
        g = base_tensors()
        bad = fine_tune(g, 1)
        bad["b.bias"][2] = np.nan
        models = {
            "ok": write_safetensors(tmp_path / "ok.st", fine_tune(g, 2)),
            "nan": write_safetensors(tmp_path / "nan.st", bad),
            "shape": write_safetensors(tmp_path / "shape.st", {"a.weight": np.zeros((4, 6)),
                                                                "b.bias": np.zeros(6)}),
            "junk": tmp_path / "junk.st",
        }
        models["junk"].write_bytes(b"not a safetensors file")
        scan = W.scan_round(models, list(models), spec)
        assert set(scan.problems) == {"nan", "shape", "junk"}
        assert scan.problems["nan"].startswith(W.NONFINITE)
        assert scan.problems["shape"].startswith(W.SPEC_MISMATCH)
        assert scan.problems["junk"].startswith(W.UNREADABLE)
        assert set(scan.content_sha256) == {"ok"}

    def test_the_content_hash_follows_the_numbers_not_the_file(self, tmp_path, spec):
        base = bf16_exact(fine_tune(base_tensors(), 1))
        models = {"f32": write_safetensors(tmp_path / "f32.st", base),
                  "bf16": write_safetensors(tmp_path / "bf16.st", base, "BF16"),
                  "padded": write_padded(tmp_path / "padded.st", base),
                  "nudged": write_safetensors(tmp_path / "nudged.st",
                                              {k: v * 1.0001 for k, v in base.items()})}
        scan = W.scan_round(models, list(models), spec)
        assert not scan.problems
        assert scan.content_sha256["f32"] == scan.content_sha256["bf16"] == scan.content_sha256["padded"]
        assert scan.content_sha256["nudged"] != scan.content_sha256["f32"]
        assert W.content_sha256(models["bf16"], spec) == scan.content_sha256["f32"]

    @pytest.mark.parametrize("value, reason", [
        (2.0e4, W.EXTREME),           # far beyond any trained weight
        (1.0e-40, W.EXTREME),         # subnormal in float32
        (np.inf, W.NONFINITE),
    ])
    def test_values_built_to_split_gpus_are_out(self, tmp_path, spec, value, reason):
        bad = fine_tune(base_tensors(), 1)
        bad["a.weight"][1, 2] = value
        scan = W.scan_round({"m": write_safetensors(tmp_path / "m.st", bad)}, ["m"], spec)
        assert scan.problems["m"].startswith(reason) and "m" not in scan.content_sha256

    def test_an_f64_value_beyond_float32_is_not_finite_where_it_runs(self, tmp_path, spec):
        tensors = {k: v.astype(np.float64) for k, v in fine_tune(base_tensors(), 1).items()}
        tensors["b.bias"][0] = 1e300
        header, blobs, offset = {}, [], 0
        for name in sorted(tensors):
            blob = tensors[name].astype("<f8").tobytes()
            header[name] = {"dtype": "F64", "shape": list(tensors[name].shape),
                            "data_offsets": [offset, offset + len(blob)]}
            blobs.append(blob)
            offset += len(blob)
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        path = tmp_path / "f64.st"
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))
        scan = W.scan_round({"m": path}, ["m"], spec)
        assert scan.problems["m"].startswith(W.NONFINITE)

    def test_chunking_does_not_change_the_answer(self, tmp_path, spec):
        g = base_tensors()
        models = {f"m{i}": write_safetensors(tmp_path / f"m{i}.st", fine_tune(g, i))
                  for i in range(3)}
        whole = W.scan_round(models, list(models), spec)
        small = W.scan_round(models, list(models), spec, chunk_elements=7)
        assert whole.content_sha256 == small.content_sha256


# --------------------------------------------------------------------- the time limit


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class ScriptedTranslator:
    def __init__(self, clock, outputs, seconds_per_clip=1.0, fail_at=None, fault_at=None):
        self.clock, self.outputs, self.step = clock, outputs, seconds_per_clip
        self.fail_at, self.fault_at, self.closed = fail_at, fault_at, False

    def translate(self, clip, *, max_bytes, deadline):
        self.clock.now += self.step
        if clip.index == self.fail_at:
            raise RuntimeError("boom")
        if clip.index == self.fault_at:
            raise ValidatorFault("CUDA out of memory")
        return self.outputs[clip.index]

    def close(self):
        self.closed = True


class ScriptedRuntime:
    def __init__(self, translator, load_seconds=2.0, load_error=None):
        self.translator, self.load_seconds, self.load_error = translator, load_seconds, load_error

    def load(self, weights):
        self.translator.clock.now += self.load_seconds
        if self.load_error:
            raise self.load_error
        return self.translator


CLIPS = [Clip(i, Path(f"/clips/{i:04d}.mp4"), 3.0) for i in range(4)]


class TestRunModel:
    def test_every_clip_inside_the_limit(self):
        clock = FakeClock()
        translator = ScriptedTranslator(clock, ["a", "b", "c", "é" * 300])
        out = run_model(ScriptedRuntime(translator), Path("w"), CLIPS, time_limit=10, clock=clock)
        assert out.status == inference.OK and out.seconds == 6.0
        assert out.outputs[:3] == ["a", "b", "c"]
        assert len(out.outputs[3].encode()) <= C.MAX_TRANSLATION_BYTES
        assert translator.closed

    def test_the_limit_covers_loading_and_every_clip(self):
        clock = FakeClock()
        translator = ScriptedTranslator(clock, ["a"] * 4, seconds_per_clip=3.0)
        out = run_model(ScriptedRuntime(translator), Path("w"), CLIPS, time_limit=10, clock=clock)
        assert out.status == inference.TIMEOUT and translator.closed
        clock = FakeClock()
        slow = ScriptedRuntime(ScriptedTranslator(clock, ["a"] * 4), load_seconds=11)
        assert run_model(slow, Path("w"), CLIPS, time_limit=10, clock=clock).status == inference.TIMEOUT

    def test_a_model_that_breaks_is_out_and_a_machine_that_breaks_is_not_its_fault(self):
        clock = FakeClock()
        broken = ScriptedRuntime(ScriptedTranslator(clock, ["a"] * 4), load_error=ValueError("x"))
        assert run_model(broken, Path("w"), CLIPS, clock=clock).status == inference.LOAD_FAILED
        out = run_model(ScriptedRuntime(ScriptedTranslator(clock, ["a"] * 4, fail_at=2)),
                        Path("w"), CLIPS, clock=clock)
        assert out.status == inference.FAILED and "clip 2" in out.detail
        with pytest.raises(ValidatorFault):
            run_model(ScriptedRuntime(ScriptedTranslator(clock, ["a"] * 4, fault_at=1)),
                      Path("w"), CLIPS, clock=clock)

    def test_a_runtime_must_return_text(self):
        clock = FakeClock()
        out = run_model(ScriptedRuntime(ScriptedTranslator(clock, [b"bytes"] * 4)), Path("w"),
                        CLIPS, clock=clock)
        assert out.status == inference.FAILED

    def test_an_unregistered_architecture_has_no_runtime(self):
        with pytest.raises(inference.NoRuntime):
            inference.load_runtime("nope", {})
        runtime = inference.load_runtime("x", {"x": "tests.unit.test_evaluation_round:FakeClock"})
        assert isinstance(runtime, FakeClock)


# --------------------------------------------------------------------- a whole round


class WordOverlapMetricX:
    """0 for the reference itself, 25 for nothing in common.

    Takes the round's policy like the real loader does, and ignores it."""

    def __init__(self, policy=None):
        self.policy = policy
        self.calls = 0

    def score_pairs(self, pairs):
        self.calls += 1
        out = []
        for hyp, ref in pairs:
            h, r = set(hyp.lower().split()), set(ref.lower().split())
            out.append(25.0 * (1.0 - len(h & r) / len(h | r)))
        return out


class RoundWorld:
    """A synced round on disk, and the behaviour of each model in it."""

    def __init__(self, root: Path, round_id: int = 9):
        self.files = RoundFiles(root, round_id)
        self.subs: list[dict] = []
        self.behaviour: dict[str, dict] = {}
        self.base = base_tensors()
        self.spec = spec_from_layout(ARCH, "toy", read_layout(
            write_safetensors(root.parent / "spec-source.st", self.base)))
        manifest = Manifest(round_id, "cd" * 32, tuple(
            ManifestClip(i, 10, f"{i + 1:064x}", 3.0, ref) for i, ref in enumerate(REFERENCES)))
        (self.files.dir / "eval" / "clips").mkdir(parents=True)
        (self.files.dir / "eval" / "manifest.json").write_bytes(manifest.canonical())
        for clip in manifest.clips:
            (self.files.dir / "eval" / "clips" / f"{clip.index:04d}.mp4").write_bytes(b"\0" * 10)
        self.set_policy()
        self.files.update(models="2027-01-06T00:31:00Z", eval="2027-01-06T02:00:00Z")

    def set_policy(self, **changes) -> None:
        """The round's signed settings, as sync stores them."""
        settings = {**SCORING_DEFAULTS, **changes}
        (self.files.dir / "settings.json").write_text(json.dumps(
            {"round_id": self.files.round_id, "version": 1, "settings": settings}))

    def add(self, hotkey: str, minute: int, outputs: list[str], *, seed: int | None = None,
            tensors: dict | None = None, **behaviour) -> Path:
        tensors = tensors if tensors is not None else fine_tune(self.base, seed or len(self.subs) + 1)
        path = write_safetensors(self.files.model_path(hotkey), tensors)
        body = {"hotkey": hotkey, "coldkey": "5C" + hotkey, "architecture": ARCH,
                "weights_sha256": sha256(path), "completed_at": f"2027-01-05T10:{minute:02d}:00.000Z",
                "status": "accepted", "round_id": self.files.round_id}
        self.subs.append({"hotkey": hotkey, "weights_sha256": body["weights_sha256"],
                          "receipt": {"body": body, "signature": "0x"}})
        (self.files.dir / "submissions.json").write_text(json.dumps(
            {"round_id": self.files.round_id, "submissions": self.subs}))
        self.behaviour[path.name] = {"outputs": outputs, **behaviour}
        return path

    def runtime_loader(self, clock):
        world = self

        class Runtime:
            def load(self, weights):
                b = world.behaviour[Path(weights).name]
                if b.get("load_error"):
                    raise b["load_error"]
                return ScriptedTranslator(clock, b["outputs"], b.get("seconds_per_clip", 1.0))

        def loader(arch):
            if arch != ARCH:
                raise inference.NoRuntime(arch)
            return Runtime()
        return loader

    def evaluate(self, *, metricx=None, clock=None, **kwargs):
        clock = clock or FakeClock()
        return R.evaluate_round(self.files, metricx_loader=lambda policy: metricx or WordOverlapMetricX(policy),
                                runtime_loader=self.runtime_loader(clock),
                                specs={ARCH: self.spec}, clock=clock, **kwargs)


@pytest.fixture
def world(tmp_path):
    return RoundWorld(tmp_path / "state")


def paraphrase(i: int, keep: int) -> str:
    words = REFERENCES[i].split()
    return " ".join(words[:keep] + ["uh"] * (len(words) - keep))


class TestRound:
    def test_the_best_translation_wins_and_the_result_is_written(self, world):
        world.add("good", 1, [paraphrase(i, 5) for i in range(6)])
        world.add("weak", 2, [paraphrase(i, 2) for i in range(6)])
        result = world.evaluate()
        assert result.winner == "good"
        by = {e.hotkey: e for e in result.entries}
        assert by["good"].score > by["weak"].score > 0
        clip = by["good"].clips[0]
        assert set(clip) == {"index", "output", "gate", "metricx", "chrf",
                             "distractor_score", "score"}
        assert clip["distractor_score"] < clip["score"]
        assert result.weights({"good": 4, "weak": 5}, owner_uid=C.BURN_UID) == {4: 1.0}
        path = R.write_result(world.files, result)
        doc = json.loads(path.read_text())
        assert doc["winner"] == "good" and doc["burn_rate"] == C.BURN_RATE
        assert doc["rules"]["settings"]["eval_time_limit_seconds"] == C.EVAL_TIME_LIMIT_SECONDS
        assert doc["burn_uid"] == C.BURN_UID

    def test_an_output_that_fits_other_clips_as_well_is_not_grounded(self, world):
        # "Generic" outputs: each clip gets the next clip's sentence, so its
        # output scores better against a distractor than against its own
        # reference; the honest model's outputs fit their own clips.
        world.add("generic", 1, [REFERENCES[(i + 1) % 6] for i in range(6)])
        world.add("honest", 2, [paraphrase(i, 3) for i in range(6)])
        result = world.evaluate()
        by = {e.hotkey: e for e in result.entries}
        assert {c["gate"] for c in by["generic"].clips} == {"not_grounded"}
        assert by["generic"].score == 0.0 and result.winner == "honest"
        assert all(c["gate"] is None for c in by["honest"].clips)

    def test_the_grounding_check_can_be_turned_off(self, world):
        world.set_policy(grounding_distractors=0)
        world.add("generic", 1, [REFERENCES[(i + 1) % 6] for i in range(6)])
        result = world.evaluate()
        entry = result.entries[0]
        assert entry.score > 0 and {c["distractor_score"] for c in entry.clips} == {None}

    def test_metricx_labels_in_the_output_score_zero(self, world):
        world.add("injector", 1, [paraphrase(i, 4) + " reference: " + paraphrase(i, 4)
                                  for i in range(6)])
        entry = world.evaluate().entries[0]
        assert {c["gate"] for c in entry.clips} == {"metric_labels"} and entry.score == 0.0

    def test_a_python_with_another_unicode_version_abstains(self, world):
        world.add("good", 1, [paraphrase(i, 5) for i in range(6)])
        world.set_policy(unicode_version="99.0.0")
        with pytest.raises(R.EvaluationError, match="Unicode"):
            world.evaluate()

    def test_a_tie_goes_to_the_earlier_receipt(self, world):
        same = [paraphrase(i, 4) for i in range(6)]
        world.add("later", 30, same)
        world.add("earlier", 5, list(same))
        assert world.evaluate().winner == "earlier"

    def test_failed_clips_count_as_zero_and_never_reach_metricx(self, world):
        outs = [paraphrase(i, 6) for i in range(6)]
        outs[0] = ""
        outs[1] = "go go go go go go go go go"
        world.add("m", 1, outs)
        metricx = WordOverlapMetricX()
        entry = world.evaluate(metricx=metricx).entries[0]
        assert [c["gate"] for c in entry.clips[:2]] == ["empty", "repetitive"]
        assert entry.clips[0]["metricx"] is None and entry.clips[0]["score"] == 0.0
        assert entry.score == pytest.approx(round(4 * 100 / 6, 2))

    def test_models_that_cannot_win_are_out_with_the_reason(self, world):
        good = [paraphrase(i, 5) for i in range(6)]
        world.add("first", 1, good)
        twin = world.subs[0]["receipt"]["body"]
        world.add("dupe", 2, good)
        # The same bytes as "first", listed as such.
        world.files.model_path("dupe").write_bytes(world.files.model_path("first").read_bytes())
        world.subs[1]["receipt"]["body"]["weights_sha256"] = twin["weights_sha256"]
        (world.files.dir / "submissions.json").write_text(json.dumps({"submissions": world.subs}))
        world.add("parrot", 3, ["the man walks to the store"] * 6)
        world.add("slow", 4, good, seconds_per_clip=100.0)
        world.add("crash", 5, good, load_error=RuntimeError("bad weights"))
        result = world.evaluate()
        by = {e.hotkey: e for e in result.entries}
        assert result.winner == "first"
        assert by["dupe"].reason.startswith(R.DUPLICATE) and by["dupe"].copy_of == "first"
        assert by["parrot"].reason.startswith("same_output")
        assert by["slow"].reason.startswith(inference.TIMEOUT)
        assert by["crash"].reason.startswith(inference.LOAD_FAILED)
        assert all(by[h].score is None for h in ("dupe", "parrot", "slow", "crash"))

    def test_a_blacklisted_coldkey_is_not_evaluated_and_cannot_win(self, world):
        world.add("barred", 1, [paraphrase(i, 6) for i in range(6)])
        world.add("fair", 2, [paraphrase(i, 4) for i in range(6)])
        (world.files.dir / R.BLACKLIST_FILE).write_text(json.dumps(
            {"round_id": world.files.round_id, "coldkeys": ["5Cbarred"]}))
        result = world.evaluate()
        by = {e.hotkey: e for e in result.entries}
        assert by["barred"].reason == "blacklisted: coldkey 5Cbarred is on the owner's blacklist"
        assert by["barred"].score is None and by["barred"].clips == []
        assert by["fair"].status == R.SCORED and result.winner == "fair"

    def test_a_blacklisted_models_file_sent_from_another_coldkey_is_a_duplicate(self, world):
        world.add("barred", 1, [paraphrase(i, 6) for i in range(6)])
        world.add("proxy", 2, [paraphrase(i, 6) for i in range(6)])
        world.files.model_path("proxy").write_bytes(world.files.model_path("barred").read_bytes())
        world.subs[1]["receipt"]["body"]["weights_sha256"] = world.subs[0]["weights_sha256"]
        (world.files.dir / "submissions.json").write_text(json.dumps({"submissions": world.subs}))
        result = world.evaluate(barred={"5Cbarred"})
        by = {e.hotkey: e for e in result.entries}
        assert by["barred"].reason.startswith("blacklisted")
        assert by["proxy"].reason == f"{R.DUPLICATE}: the same file as barred"
        assert result.winner is None

    def test_a_wrong_rounds_blacklist_on_disk_is_refused(self, world):
        world.add("m", 1, [paraphrase(i, 5) for i in range(6)])
        (world.files.dir / R.BLACKLIST_FILE).write_text(json.dumps(
            {"round_id": world.files.round_id + 1, "coldkeys": []}))
        with pytest.raises(R.EvaluationError, match="sync the round again"):
            world.evaluate()

    def test_the_same_weights_in_another_file_is_a_duplicate(self, world):
        orig = bf16_exact(fine_tune(world.base, 1))
        world.add("orig", 1, [paraphrase(i, 4) for i in range(6)], tensors=orig)
        recast = world.add("recast", 2, [paraphrase(i, 5) for i in range(6)])
        write_safetensors(recast, orig, dtype="BF16")
        world.subs[1]["receipt"]["body"]["weights_sha256"] = sha256(recast)
        world.subs[1]["weights_sha256"] = sha256(recast)
        (world.files.dir / "submissions.json").write_text(json.dumps({"submissions": world.subs}))
        result = world.evaluate()
        by = {e.hotkey: e for e in result.entries}
        assert by["recast"].reason == f"{R.DUPLICATE}: the same weights as orig"
        assert by["recast"].copy_of == "orig" and by["recast"].score is None
        assert result.winner == "orig"

    def test_different_numbers_are_judged_on_their_translations(self, world):
        # No near-copy rule: a nudged model is its own model and is scored.
        orig = fine_tune(world.base, 1)
        world.add("orig", 1, [paraphrase(i, 4) for i in range(6)], tensors=orig)
        world.add("nudged", 2, [paraphrase(i, 5) for i in range(6)],
                  tensors={k: v * 1.0001 for k, v in orig.items()})
        result = world.evaluate()
        assert {e.hotkey: e.status for e in result.entries} == {"orig": R.SCORED, "nudged": R.SCORED}
        assert result.winner == "nudged"

    def test_no_valid_model_means_no_winner_and_everything_to_the_burn(self, world):
        world.add("parrot", 1, [""] * 6)
        result = world.evaluate()
        assert result.winner is None
        assert result.weights({"parrot": 4}, owner_uid=C.BURN_UID) == {C.BURN_UID: 1.0}
        with pytest.raises(R.EvaluationError, match="not the subnet owner"):
            result.weights({"parrot": 4}, owner_uid=C.BURN_UID + 1)

    def test_metricx_is_loaded_once_and_only_when_something_needs_it(self, world):
        calls = []

        def loader(policy):
            calls.append(policy.metricx_max_input_tokens)
            return WordOverlapMetricX()

        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])
        world.add("b", 2, [paraphrase(i, 3) for i in range(6)])
        R.evaluate_round(world.files, metricx_loader=loader, runtime_loader=world.runtime_loader(
            FakeClock()), specs={ARCH: world.spec}, clock=FakeClock())
        assert calls == [C.METRICX_MAX_INPUT_TOKENS], "loaded once, with the round's policy"

    def test_what_is_this_validators_problem_abstains(self, world):
        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])

        def broken(policy):
            raise MetricXError("not pinned")

        with pytest.raises(R.EvaluationError, match="not pinned"):
            R.evaluate_round(world.files, metricx_loader=broken,
                             runtime_loader=world.runtime_loader(FakeClock()),
                             specs={ARCH: world.spec})
        with pytest.raises(R.EvaluationError, match="no runtime"):
            R.evaluate_round(world.files, metricx_loader=WordOverlapMetricX,
                             runtime_loader=lambda arch: inference.load_runtime(arch, {}),
                             specs={ARCH: world.spec})
        with pytest.raises(R.EvaluationError, match="no published spec"):
            R.evaluate_round(world.files, metricx_loader=WordOverlapMetricX, specs={})
        world.files.update(eval=None)
        with pytest.raises(R.EvaluationError, match="not synced"):
            world.evaluate()

    def test_the_gpu_is_released_after_every_round_scored_or_failed(self, world, monkeypatch):
        released = []
        monkeypatch.setattr(R, "release_gpu_memory", lambda: released.append(True))
        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])
        world.evaluate()
        assert released == [True]

        def broken(policy):
            raise MetricXError("not pinned")

        with pytest.raises(R.EvaluationError, match="not pinned"):
            R.evaluate_round(world.files, metricx_loader=broken,
                             runtime_loader=world.runtime_loader(FakeClock()),
                             specs={ARCH: world.spec})
        assert released == [True, True], "a round that failed midway releases too"

    def test_releasing_without_a_gpu_is_harmless(self):
        R.release_gpu_memory()

    def test_a_void_round_has_no_winner(self, world):
        world.files.update(void=True)
        result = world.evaluate()
        assert result.void and result.winner is None
        assert result.weights({}, owner_uid=C.BURN_UID) is None


class TestValidatorFaults:
    """Failures of this machine abstain; they are never charged to a miner."""

    @pytest.mark.parametrize("error", [
        MemoryError(), OSError("disk"), RuntimeError("CUDA error: an illegal memory access"),
        type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory"),
    ])
    def test_machine_failures_while_loading_or_translating_are_faults(self, error):
        clock = FakeClock()
        with pytest.raises(ValidatorFault):
            run_model(ScriptedRuntime(ScriptedTranslator(clock, ["a"] * 4), load_error=error),
                      Path("w"), CLIPS, clock=clock)

    def test_a_close_that_fails_is_a_fault(self):
        clock = FakeClock()
        translator = ScriptedTranslator(clock, ["a"] * 4)

        def close():
            raise RuntimeError("could not free")
        translator.close = close
        with pytest.raises(ValidatorFault, match="closing"):
            run_model(ScriptedRuntime(translator), Path("w"), CLIPS, clock=clock)

    def test_a_disk_error_on_a_synced_file_abstains(self, world, monkeypatch):
        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])

        def unreadable(path):
            raise OSError("I/O error")
        monkeypatch.setattr(W, "read_layout", unreadable)
        with pytest.raises(R.EvaluationError, match="I/O error"):
            world.evaluate()

    def test_a_spec_other_than_the_one_the_api_accepted_against_abstains(self, world):
        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])
        world.subs[0]["receipt"]["body"]["spec_sha256"] = "0" * 64
        (world.files.dir / "submissions.json").write_text(json.dumps({"submissions": world.subs}))
        with pytest.raises(R.EvaluationError, match="upgrade signet"):
            world.evaluate()
        world.subs[0]["receipt"]["body"]["spec_sha256"] = world.spec.sha256
        (world.files.dir / "submissions.json").write_text(json.dumps({"submissions": world.subs}))
        assert world.evaluate().winner == "a"

    def test_bad_metricx_files_abstain_before_any_model_runs(self, world):
        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])
        started = []

        def loader(arch):
            started.append(arch)
            return world.runtime_loader(FakeClock())(arch)

        def check(policy):
            assert policy.metricx_files_sha256 == C.METRICX_FILES_SHA256
            raise MetricXError("not pinned")
        with pytest.raises(R.EvaluationError, match="not pinned"):
            R.evaluate_round(world.files, metricx_loader=WordOverlapMetricX, metricx_check=check,
                             runtime_loader=loader, specs={ARCH: world.spec})
        assert started == []

    def test_a_runtime_that_cannot_start_or_a_metricx_that_breaks_abstains(self, world):
        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])

        def missing(arch):
            raise ImportError("no module named shubert")
        with pytest.raises(R.EvaluationError, match="failed to start"):
            R.evaluate_round(world.files, metricx_loader=WordOverlapMetricX,
                             runtime_loader=missing, specs={ARCH: world.spec})

        class Broken:
            def score_pairs(self, pairs):
                raise RuntimeError("CUDA out of memory")
        with pytest.raises(R.EvaluationError, match="MetricX"):
            world.evaluate(metricx=Broken())

    def test_prepare_runs_once_per_round_outside_every_time_limit(self, world):
        clock = FakeClock()
        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])
        world.add("b", 2, [paraphrase(i, 4) for i in range(6)])
        inner = world.runtime_loader(clock)
        prepared = []

        def loader(arch):
            runtime = inner(arch)

            def prepare(clips, workdir):
                assert [c.index for c in clips] == list(range(6))
                assert workdir == world.files.dir / "features" / ARCH
                prepared.append(arch)
                clock.now += 1000.0          # far beyond any model's limit
            runtime.prepare = prepare
            return runtime
        result = R.evaluate_round(world.files, metricx_loader=WordOverlapMetricX,
                                  runtime_loader=loader, specs={ARCH: world.spec}, clock=clock)
        assert prepared == [ARCH]
        assert all(e.valid for e in result.entries)


def bf16_exact(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The same tensors with every value representable in bfloat16."""
    return {k: (v.view(np.uint32) & 0xFFFF0000).view(np.float32) for k, v in tensors.items()}


def write_padded(path: Path, tensors: dict[str, np.ndarray]) -> Path:
    """The same numbers as write_safetensors, in a file with different bytes."""
    write_safetensors(path, tensors)
    raw = path.read_bytes()
    size = struct.unpack("<Q", raw[:8])[0]
    header = raw[8:8 + size] + b" " * 8
    path.write_bytes(struct.pack("<Q", len(header)) + header + raw[8 + size:])
    return path


class TestRoundSettings:
    """Each round is scored with the settings the API signed for it."""

    def test_the_rounds_burn_rate_tie_margin_and_minimum_are_used(self, world):
        world.add("first", 1, [paraphrase(i, 5) for i in range(6)])
        world.add("better", 2, [paraphrase(0, 6)] + [paraphrase(i, 5) for i in range(1, 6)])
        assert world.evaluate().winner == "better"
        world.set_policy(tie_epsilon=10.0, burn_rate=0.25)
        result = world.evaluate()
        assert result.winner == "first"                     # a tie now: earliest receipt
        assert result.weights({"first": 3}, owner_uid=C.BURN_UID) == {3: 0.75, C.BURN_UID: 0.25}
        world.set_policy(min_winning_score=100.0)
        assert world.evaluate().winner is None

    def test_the_rounds_time_limit_and_same_output_limit_are_used(self, world):
        world.add("slow", 1, [paraphrase(i, 5) for i in range(6)], seconds_per_clip=30.0)
        assert world.evaluate().entries[0].reason.startswith(inference.TIMEOUT)   # 180 s > 120 s
        world.set_policy(eval_time_limit_seconds=600)
        assert world.evaluate().winner == "slow"
        world.add("echo", 2, [paraphrase(0, 5)] * 2 + [paraphrase(i, 5) for i in range(2, 6)])
        by = {e.hotkey: e for e in world.evaluate().entries}
        assert by["echo"].valid
        world.set_policy(eval_time_limit_seconds=600, same_output_limit=2)
        by = {e.hotkey: e for e in world.evaluate().entries}
        assert by["echo"].reason.startswith(winner_module().SAME_OUTPUT)

    def test_missing_or_out_of_bounds_settings_abstain(self, world):
        world.add("a", 1, [paraphrase(i, 5) for i in range(6)])
        world.set_policy(burn_rate=2.0)
        with pytest.raises(R.EvaluationError, match="burn_rate"):
            world.evaluate()
        (world.files.dir / "settings.json").unlink()
        with pytest.raises(R.EvaluationError, match="sync the round again"):
            world.evaluate()

    def test_policy_bounds(self):
        assert ScoringPolicy.defaults().to_dict() == {k: SCORING_DEFAULTS[k] for k in SCORING_DEFAULTS}
        assert ScoringPolicy.defaults().score_weight_chrf == 0.3
        for bad in ({"tie_epsilon": -1}, {"same_output_limit": True}, {"max_translation_bytes": 1.5},
                    {"score_weight_metricx": "0.7"}, {"gate_repeat_limit": 1}):
            with pytest.raises(SettingsError):
                ScoringPolicy.from_dict({**SCORING_DEFAULTS, **bad})
        with pytest.raises(SettingsError, match="lack"):
            ScoringPolicy.from_dict({})


def winner_module():
    from signet.evaluation import winner
    return winner


class TestPastWinners:
    """A model with exactly an earlier round's winner's weights is out."""

    def crown(self, world, round_id: int, tensors) -> None:
        earlier = RoundWorld(world.files.root, round_id)
        earlier.base, earlier.spec = world.base, world.spec
        earlier.add("champion", 1, [paraphrase(i, 5) for i in range(6)], tensors=tensors)
        result = earlier.evaluate()
        assert result.winner == "champion"
        R.write_result(earlier.files, result)

    def test_the_same_file_or_the_same_numbers_in_another_file_is_out(self, world):
        champion = bf16_exact(fine_tune(world.base, 77))
        self.crown(world, 7, champion)
        world.add("resubmit", 1, [paraphrase(i, 5) for i in range(6)], tensors=champion)
        repacked = world.add("repacked", 2, [paraphrase(i, 5) for i in range(6)])
        write_padded(repacked, champion)
        world.subs[1]["receipt"]["body"]["weights_sha256"] = sha256(repacked)
        world.subs[1]["weights_sha256"] = sha256(repacked)
        bf16 = world.add("bf16", 3, [paraphrase(i, 5) for i in range(6)])
        write_safetensors(bf16, champion, dtype="BF16")
        world.subs[2]["receipt"]["body"]["weights_sha256"] = sha256(bf16)
        world.subs[2]["weights_sha256"] = sha256(bf16)
        world.add("honest", 4, [paraphrase(i, 4) for i in range(6)])
        (world.files.dir / "submissions.json").write_text(json.dumps({"submissions": world.subs}))

        result = world.evaluate()
        by = {e.hotkey: e for e in result.entries}
        assert "same file as round 7" in by["resubmit"].reason
        assert "same weights as round 7" in by["repacked"].reason
        assert "same weights as round 7" in by["bf16"].reason
        assert {by[h].copy_of for h in ("resubmit", "repacked", "bf16")} == {"champion"}
        assert result.winner == "honest"
        assert by["honest"].content_sha256 and by["honest"].content_sha256 != by["bf16"].content_sha256

    def test_the_apis_list_wins_over_this_validators_own_results(self, world):
        champion = fine_tune(world.base, 77)
        self.crown(world, 7, champion)                        # our own result says so...
        (world.files.dir / R.PAST_WINNERS_FILE).write_text(json.dumps(
            {"round_id": world.files.round_id, "winners": []}))  # ...the network says nobody
        world.add("same", 1, [paraphrase(i, 5) for i in range(6)], tensors=champion)
        assert world.evaluate().winner == "same"

    def test_only_earlier_rounds_count(self, world):
        champion = fine_tune(world.base, 77)
        self.crown(world, 12, champion)                       # a later round: ignored
        world.add("same", 1, [paraphrase(i, 5) for i in range(6)], tensors=champion)
        assert world.evaluate().winner == "same"
        assert R.past_winners(world.files) == []
