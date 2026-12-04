"""The architecture: its spec, its weights files, decoding and the training helpers.

Decoding and file handling are tested on a tiny configuration of the same
classes (the real model is 670M parameters); the spec is tested on the real
configuration, built on the meta device, which allocates nothing.
"""

from __future__ import annotations

import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from signet.model import config as K  # noqa: E402
from signet.model import translator as T  # noqa: E402
from signet.model.sign_encoder import SignEncoder, fold_weight_norm  # noqa: E402

TINY_ENCODER = K.EncoderConfig(dim=32, layers=2, heads=4, ffn_dim=64, conv_pos=4,
                               conv_pos_groups=2, intermediate_dim=32, dropout=0.0,
                               attention_dropout=0.0)
TINY_T5 = {**K.BYT5_BASE, "d_model": 48, "d_kv": 12, "d_ff": 64, "num_layers": 2,
           "num_decoder_layers": 1, "num_heads": 4, "dropout_rate": 0.0}


def tiny(seed: int = 0) -> T.SignTranslator:
    model = T.build("cpu", encoder=TINY_ENCODER, t5=TINY_T5)
    model.init_fresh(seed)
    return model.eval()


def features(frames: int = 12, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    return {name: torch.randn(1, frames, K.STREAM_DIMS[name], generator=generator)
            for name in K.STREAMS}


def load_tiny(path):
    return T.load_weights(path, encoder=TINY_ENCODER, t5=TINY_T5)


# ---------------------------------------------------------------------- spec


class TestTheSpec:
    def test_the_published_spec_is_the_model_definition(self):
        """The JSON miners and the API check against must be what the code builds."""
        from signet.submission.architecture import published_specs

        assert T.spec().sha256 == published_specs()[K.ARCH_ID].sha256

    def test_size_and_tensor_count(self):
        shapes = T.build("meta").spec_shapes()
        parameters = sum(int(torch.Size(s).numel()) for s in shapes.values())
        assert parameters == 670_159_900
        assert len(shapes) == 468
        assert parameters < 1_000_000_000

    def test_the_tied_embeddings_are_stored_once(self):
        shapes = T.build("meta").spec_shapes()
        assert "t5.shared.weight" in shapes
        assert not set(T.ALIASES) & set(shapes)
        assert "t5.lm_head.weight" in shapes          # ByT5 does not tie the output layer

    def test_the_encoder_names_are_shubert_s(self):
        shapes = T.build("meta").spec_shapes()
        for name in ("sign.face_proj.weight", "sign.post_extract_proj.weight",
                     "sign.encoder.pos_conv.weight", "sign.encoder.layers.11.fc2.bias",
                     "adapter.weight"):
            assert name in shapes, name
        assert shapes["sign.encoder.pos_conv.weight"] == (768, 48, 32)
        assert shapes["adapter.weight"] == (1536, 768)


# ------------------------------------------------------------------- weights


class TestWeightsFiles:
    def test_save_then_load_is_exact_and_ties_the_embeddings(self, tmp_path):
        model = tiny()
        path = T.save_weights(model, tmp_path / "m.safetensors")
        loaded = load_tiny(path)
        for name, tensor in model.stored_state().items():
            assert torch.equal(loaded.state_dict()[name], tensor), name
        shared = loaded.t5.shared.weight
        assert loaded.t5.encoder.embed_tokens.weight is shared
        assert loaded.t5.decoder.embed_tokens.weight is shared

    def test_the_file_bytes_do_not_depend_on_the_run(self, tmp_path):
        """safetensors orders several metadata keys differently from run to run."""
        model = tiny()
        a = T.save_weights(model, tmp_path / "a.safetensors").read_bytes()
        b = T.save_weights(model, tmp_path / "b.safetensors").read_bytes()
        assert a == b

    def test_a_bfloat16_file_is_computed_in_float32(self, tmp_path):
        path = T.save_weights(tiny(), tmp_path / "m.safetensors", dtype=torch.bfloat16)
        loaded = load_tiny(path)
        assert {t.dtype for t in loaded.state_dict().values()} == {torch.float32}

    def _rewrite(self, tmp_path, change):
        from safetensors.torch import save_file

        state = dict(tiny().stored_state())
        change(state)
        path = tmp_path / "bad.safetensors"
        save_file(state, str(path))
        return path

    def test_a_missing_tensor_is_refused(self, tmp_path):
        path = self._rewrite(tmp_path, lambda s: s.pop("adapter.bias"))
        with pytest.raises(T.WeightsError, match="missing"):
            load_tiny(path)

    def test_an_extra_tensor_is_refused(self, tmp_path):
        path = self._rewrite(tmp_path, lambda s: s.__setitem__("extra", torch.zeros(1)))
        with pytest.raises(T.WeightsError, match="unexpected"):
            load_tiny(path)

    def test_an_alias_stored_separately_is_refused(self, tmp_path):
        """Otherwise a file could carry a second, different input embedding."""
        path = self._rewrite(tmp_path, lambda s: s.__setitem__(
            "t5.encoder.embed_tokens.weight", s["t5.shared.weight"].clone()))
        with pytest.raises(T.WeightsError):
            load_tiny(path)

    def test_a_wrong_shape_is_refused(self, tmp_path):
        path = self._rewrite(tmp_path, lambda s: s.__setitem__(
            "adapter.bias", torch.zeros(TINY_T5["d_model"] + 1)))
        with pytest.raises(T.WeightsError, match="shape"):
            load_tiny(path)

    def test_an_integer_tensor_is_refused(self, tmp_path):
        path = self._rewrite(tmp_path, lambda s: s.__setitem__(
            "adapter.bias", torch.zeros(TINY_T5["d_model"], dtype=torch.int32)))
        with pytest.raises(T.WeightsError, match="dtype"):
            load_tiny(path)


# ------------------------------------------------------------------ decoding


class ForcedLogits:
    """Makes the output layer emit a fixed token sequence, one per step."""

    def __init__(self, model: T.SignTranslator, tokens: list[int]):
        self.tokens, self.step = tokens, 0
        model.t5.lm_head.register_forward_hook(self)

    def __call__(self, module, inputs, output):
        token = self.tokens[min(self.step, len(self.tokens) - 1)]
        self.step += 1
        forced = torch.full_like(output, -1e4)
        forced[..., token] = 1e4
        return forced


class TestDecoding:
    def test_bytes_until_the_end_token(self):
        model = tiny()
        ForcedLogits(model, [*(b + K.BYTE_OFFSET for b in b"hi!"), K.EOS_ID, 70])
        assert model.translate(features(), max_bytes=100) == "hi!"

    def test_the_byte_cap_stops_decoding(self):
        model = tiny()
        ForcedLogits(model, [ord("a") + K.BYTE_OFFSET])
        assert model.translate(features(), max_bytes=7) == "aaaaaaa"

    def test_any_token_that_is_not_a_byte_ends_the_translation(self):
        # Otherwise a model could burn decoding steps (and the time limit) on
        # tokens that never reach its output.
        for stop in (K.PAD_ID, K.BYTE_OFFSET + 256, K.BYTE_OFFSET - 1):
            model = tiny()
            forced = ForcedLogits(model, [ord("a") + K.BYTE_OFFSET, stop,
                                          ord("b") + K.BYTE_OFFSET])
            assert model.translate(features(), max_bytes=50) == "a"
            assert forced.step == 2

    def test_a_cut_multibyte_character_is_dropped(self):
        model = tiny()
        ForcedLogits(model, [*(b + K.BYTE_OFFSET for b in "é".encode() * 3)])
        assert model.translate(features(), max_bytes=5) == "éé"

    def test_the_deadline_stops_decoding(self):
        model = tiny()
        ForcedLogits(model, [ord("a") + K.BYTE_OFFSET])
        ticks = iter(range(1000))             # one tick per step: 0, 1, 2, 3 are in time
        out = model.translate(features(), max_bytes=100, deadline=3.0,
                              clock=lambda: float(next(ticks)))
        assert out == "aaaa"

    def test_decoding_is_deterministic(self):
        model = tiny(seed=3)
        x = features(seed=1)
        assert model.translate(x, max_bytes=40) == model.translate(x, max_bytes=40)

    def test_a_loaded_model_decodes_like_the_saved_one(self, tmp_path):
        model = tiny(seed=5)
        loaded = load_tiny(T.save_weights(model, tmp_path / "m.safetensors"))
        x = features(seed=2)
        assert loaded.translate(x, max_bytes=30) == model.translate(x, max_bytes=30)


class TestTheEncoder:
    def test_padding_does_not_change_the_real_frames(self):
        """Batching for training pads clips; the padded frames must not leak in."""
        torch.manual_seed(0)
        encoder = SignEncoder(TINY_ENCODER).eval()
        x = features(frames=9, seed=4)
        alone = encoder(*(x[s] for s in K.STREAMS))
        padded = {s: torch.cat([x[s], torch.randn(1, 5, x[s].shape[2])], dim=1) for s in K.STREAMS}
        mask = torch.zeros(1, 14, dtype=torch.bool)
        mask[:, 9:] = True
        together = encoder(*(padded[s] for s in K.STREAMS), padding_mask=mask)
        assert torch.allclose(together[:, :9], alone, atol=1e-5)

    def test_weight_norm_folds_to_torch_s_weight(self):
        conv = torch.nn.Conv1d(8, 8, kernel_size=4, groups=2)
        conv = torch.nn.utils.parametrizations.weight_norm(conv, name="weight", dim=2)
        g = conv.parametrizations.weight.original0.detach()
        v = conv.parametrizations.weight.original1.detach()
        assert torch.allclose(fold_weight_norm(g, v, dim=2), conv.weight.detach(), atol=1e-6)

    def test_the_training_loss_is_finite_and_has_gradients(self):
        from signet.model.training import collate, labels_for

        model = tiny().train()
        batch, mask = collate([{k: v[0] for k, v in features(frames=n, seed=n).items()}
                               for n in (6, 9)])
        loss = model(batch, labels_for(["a b", "hello"], 64), padding_mask=mask)
        loss.backward()
        assert torch.isfinite(loss)
        assert model.adapter.weight.grad is not None


# ------------------------------------------------------------------ training


class TestTrainingHelpers:
    def test_text_becomes_bytes_then_the_end_token(self):
        assert T.encode_text("Hi") == [ord("H") + 3, ord("i") + 3, K.EOS_ID]
        assert T.encode_text("Hello", max_bytes=2) == [ord("H") + 3, ord("e") + 3, K.EOS_ID]

    def test_labels_are_padded_with_the_ignore_index(self):
        from signet.model.training import labels_for

        labels = labels_for(["a", "abc"], 64)
        assert labels.tolist() == [[ord("a") + 3, K.EOS_ID, -100, -100],
                                   [ord("a") + 3, ord("b") + 3, ord("c") + 3, K.EOS_ID]]

    def test_collate_pads_and_marks_the_padding(self):
        from signet.model.training import collate

        batch, mask = collate([{k: v[0] for k, v in features(frames=n).items()} for n in (3, 5)])
        assert batch["face"].shape == (2, 5, 384)
        assert mask.tolist() == [[False] * 3 + [True] * 2, [False] * 5]
        assert torch.count_nonzero(batch["body_posture"][0, 3:]) == 0

    def test_manifests_need_an_id_and_a_text(self, tmp_path):
        from signet.model.training import Item, read_manifest

        good = tmp_path / "good.jsonl"
        good.write_text('{"id": "a", "text": "Hello."}\n\n{"id": "b", "text": "Bye."}\n')
        assert read_manifest(good) == [Item("a", "Hello."), Item("b", "Bye.")]
        bad = tmp_path / "bad.jsonl"
        bad.write_text(json.dumps({"id": 3, "text": "x"}) + "\n")
        with pytest.raises(ValueError, match="bad.jsonl:1"):
            read_manifest(bad)

    def test_batches_respect_the_frame_budget_and_cover_every_clip(self, tmp_path):
        np = pytest.importorskip("numpy")
        from signet.features.extract import save
        from signet.model.training import FeatureSet, Item

        items = []
        for i, frames in enumerate([3, 50, 7, 20, 20, 9, 31]):
            streams = {s: np.zeros((frames, K.STREAM_DIMS[s]), dtype=np.float16) for s in K.STREAMS}
            save(tmp_path / f"c{i}.safetensors", streams)
            items.append(Item(f"c{i}", "x"))
        items.append(Item("absent", "x"))                 # skipped, with a warning
        data = FeatureSet(tmp_path, items)
        assert len(data.items) == 7
        batches = data.batches(60, random.Random(0))
        assert sorted(i for b in batches for i in b) == list(range(7))
        for batch in batches:
            longest = max(data.lengths[i] for i in batch)
            assert longest * len(batch) <= 60 or len(batch) == 1
