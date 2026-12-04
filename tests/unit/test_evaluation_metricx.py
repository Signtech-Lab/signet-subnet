"""MetricX read the way Google's MT5ForRegression reads it, on a tiny random mT5.

Needs torch and transformers (the validator install); skipped without them.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from signet.evaluation.metricx import SCORE_TOKEN_ID, MetricX, metricx_input  # noqa: E402

EOS = 1


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, text, *, max_length, truncation, padding):
        self.calls.append((text, max_length, truncation, padding))
        ids = [5 + (ord(ch) % 50) for ch in text][: max_length - 1]
        return {"input_ids": ids + [EOS]}


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    config = transformers.MT5Config(vocab_size=SCORE_TOKEN_ID + 23, d_model=8, d_kv=4, d_ff=16,
                                    num_layers=1, num_decoder_layers=1, num_heads=2,
                                    tie_word_embeddings=False, decoder_start_token_id=0)
    model = transformers.MT5ForConditionalGeneration(config).eval()
    with torch.no_grad():                                  # spread the score over 0..25
        model.lm_head.weight[SCORE_TOKEN_ID] *= 200
    return model


def test_the_input_drops_the_final_eos_and_is_truncated(tiny):
    tok = FakeTokenizer()
    mx = MetricX(tiny, tok, device="cpu", max_input_tokens=12)
    ids = mx.input_ids("a cat", "the cat")
    assert tok.calls == [(metricx_input("a cat", "the cat"), 12, True, False)]
    assert len(ids) == 11 and EOS not in ids        # 12 with the EOS, which is dropped


def test_the_score_is_the_first_decoder_steps_score_token_logit_clamped(tiny):
    mx = MetricX(tiny, FakeTokenizer(), device="cpu")
    for hyp, ref in [("a cat sat", "the cat sat"), ("", "hello there"), ("x" * 40, "y")]:
        ids = torch.tensor([mx.input_ids(hyp, ref)])
        with torch.no_grad():
            logits = tiny(input_ids=ids, attention_mask=torch.ones_like(ids),
                          decoder_input_ids=torch.zeros((1, 1), dtype=torch.long)).logits
        expected = min(max(float(logits[0, 0, SCORE_TOKEN_ID]), 0.0), 25.0)
        assert mx.score(hyp, ref) == pytest.approx(expected)
    values = mx.score_pairs([("a", "b"), ("c", "d")])
    assert len(values) == 2 and all(0.0 <= v <= 25.0 for v in values)


def test_scores_repeat_exactly(tiny):
    mx = MetricX(tiny, FakeTokenizer(), device="cpu")
    first = mx.score_pairs([("one two", "one three")] * 3)
    assert first[0] == first[1] == first[2]


def test_without_a_gpu_load_refuses_unless_a_device_is_named(tmp_path):
    from signet.evaluation.metricx import MetricXError

    if torch.cuda.is_available():
        pytest.skip("this machine has a GPU")
    with pytest.raises(MetricXError, match="no GPU"):
        MetricX.load(tmp_path, verify=False)
