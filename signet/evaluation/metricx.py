"""MetricX-24, the learned metric in a clip's score.

MetricX-24 (Google, Apache-2.0) is an mT5 encoder-decoder trained to predict a
translation's error score from 0 (perfect) to 25 (worst). Its hybrid
checkpoints accept the reference without a source text, which is what sign
video needs. It is not a generator: one encoder pass over
``source: <empty> candidate: <hyp> reference: <ref>`` and one decoder step,
whose logit for ``<extra_id_10>`` is the score. Google's ``MT5ForRegression``
is exactly ``MT5ForConditionalGeneration`` read that way (untied embeddings, so
no output rescaling), which is what this module does, with the inputs built as
Google's ``predict.py`` builds them: tokenised, truncated, final EOS removed.

It runs one pair at a time in bfloat16 with deterministic kernels. Batching
would pad, and padding moves the last bits; at about 20-60 ms a pair the cost of
batch 1 is a second or two per model. Load it once per round, after every
model has run, and score every pair with the one instance.

Google publishes the checkpoints as pickle files only. ``convert`` turns one
into a directory holding ``model.safetensors``, its ``config.json`` and the mT5
tokenizer. Every file in that directory is pinned by SHA-256 in
the round's settings (``metricx_files_sha256``) and checked on every load, and
a file the pins do not list is refused: the config and the tokenizer decide the
score as much as the weights do. The conversion is deterministic (no local
paths are written into it), so every validator's directory hashes the same.

It runs on the GPU. A validator without one would score in CPU arithmetic,
which differs from everyone else's in the last bits, so ``load`` refuses unless
a device is named explicitly (tests and local experiments).
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Iterable
from pathlib import Path

from signet.common import constants as C
from signet.evaluation.scores import METRICX_WORST

#: The vocabulary entry whose logit is the score: ``<extra_id_10>``.
SCORE_TOKEN_ID = 250089

WEIGHTS_FILE = "model.safetensors"


class MetricXError(RuntimeError):
    """MetricX cannot be loaded as pinned. The validator cannot score the round."""


def metricx_input(hypothesis: str, reference: str) -> str:
    """The text MetricX reads, as Google's ``predict.py`` builds it with no source."""
    return "source: " + "" + " candidate: " + hypothesis + " reference: " + reference


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(8 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def directory_hashes(directory: Path) -> dict[str, str]:
    """File name -> SHA-256 for every file in a MetricX directory."""
    return {path.name: file_sha256(path) for path in sorted(Path(directory).iterdir())
            if path.is_file()}


def check_pins(directory: Path, pins: dict[str, str] | None = None) -> None:
    """Refuse a MetricX directory that is not exactly the pinned files."""
    pins = C.METRICX_FILES_SHA256 if pins is None else pins
    if not pins:
        raise MetricXError("MetricX is not pinned: the owner sets metricx_files_sha256 in the "
                           "settings (the dashboard's owner page); every validator must score "
                           "with the same MetricX, so this one refuses")
    if WEIGHTS_FILE not in pins:
        raise MetricXError(f"the pins do not include {WEIGHTS_FILE}")
    directory = Path(directory)
    if not directory.is_dir():
        raise MetricXError(f"{directory} does not exist; run `signet validator metricx`")
    present = {p.name for p in directory.iterdir() if p.is_file()}
    if missing := sorted(set(pins) - present):
        raise MetricXError(f"{directory} lacks {missing}; run `signet validator metricx`")
    if extra := sorted(present - set(pins)):
        raise MetricXError(f"{directory} holds files the pins do not list: {extra}")
    for name in sorted(pins):
        actual = file_sha256(directory / name)
        if actual != pins[name]:
            raise MetricXError(f"{directory / name} has sha256 {actual}, the network pins "
                               f"{pins[name]}")


def deterministic_torch():
    """Import torch set up for reproducible inference, and return it.

    ``CUBLAS_WORKSPACE_CONFIG`` only takes effect if it is set before CUDA starts,
    so set it as early as the process allows; this is a second line.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


class MetricX:
    """A loaded MetricX. ``score_pairs`` returns one unrounded score per pair."""

    def __init__(self, model, tokenizer, *, device, max_input_tokens: int = C.METRICX_MAX_INPUT_TOKENS):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_input_tokens = max_input_tokens

    @classmethod
    def load(cls, directory: str | Path, *, device: str | None = None, verify: bool = True,
             dtype: str = "bfloat16", pins: dict[str, str] | None = None,
             max_input_tokens: int = C.METRICX_MAX_INPUT_TOKENS) -> MetricX:
        directory = Path(directory)
        if verify:
            check_pins(directory, pins)
        torch = deterministic_torch()
        from transformers import AutoTokenizer, MT5ForConditionalGeneration

        if device is None:
            if not torch.cuda.is_available():
                raise MetricXError("no GPU: scoring on the CPU would not match other validators")
            device = "cuda"
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        model = MT5ForConditionalGeneration.from_pretrained(
            directory, torch_dtype=getattr(torch, dtype), local_files_only=True,
            use_safetensors=True)
        if model.config.tie_word_embeddings:
            raise MetricXError("MetricX-24 has untied embeddings; this checkpoint does not")
        if model.config.vocab_size <= SCORE_TOKEN_ID:
            raise MetricXError("this checkpoint's vocabulary has no score token")
        model.eval().to(device)
        return cls(model, tokenizer, device=device, max_input_tokens=max_input_tokens)

    def input_ids(self, hypothesis: str, reference: str) -> list[int]:
        ids = self.tokenizer(metricx_input(hypothesis, reference),
                             max_length=self.max_input_tokens, truncation=True,
                             padding=False)["input_ids"]
        return list(ids[:-1])        # predict.py drops the final EOS

    def score(self, hypothesis: str, reference: str) -> float:
        import torch

        ids = torch.tensor([self.input_ids(hypothesis, reference)], device=self.device)
        start = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        with torch.inference_mode():
            logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                decoder_input_ids=start, use_cache=False).logits
        value = float(logits[0, 0, SCORE_TOKEN_ID].float())
        if math.isnan(value):        # max(nan, 0.0) is nan: it would pass the clamp
            return METRICX_WORST
        return min(max(value, 0.0), METRICX_WORST)

    def score_pairs(self, pairs: Iterable[tuple[str, str]]) -> list[float]:
        return [self.score(hyp, ref) for hyp, ref in pairs]


def convert(dest: str | Path, *, checkpoint: str = C.METRICX_CHECKPOINT,
            tokenizer: str = C.METRICX_TOKENIZER, cache_dir: str | None = None) -> dict:
    """Download a MetricX-24 checkpoint and write it as a pinnable directory.

    The pickle shards are read with ``torch.load(weights_only=True)`` (by
    transformers), which refuses anything but tensors. ``dest`` should be empty.
    Returns every file's SHA-256: the value for the ``metricx_files_sha256`` setting.
    """
    deterministic_torch()
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, MT5ForConditionalGeneration

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    source = snapshot_download(checkpoint, cache_dir=cache_dir,
                               allow_patterns=["config.json", "*.bin", "*.bin.index.json"])
    model, info = MT5ForConditionalGeneration.from_pretrained(
        source, torch_dtype=torch.bfloat16, output_loading_info=True)
    # A key that did not map would be left at its random initial value, and the
    # metric would still run: refuse rather than pin a broken model. The
    # embed_tokens entries are views of `shared` and tied on load.
    unmapped = [k for k in (*info["missing_keys"], *info["unexpected_keys"])
                if not k.endswith("embed_tokens.weight")]
    if unmapped:
        raise MetricXError(f"{checkpoint} does not map onto MT5ForConditionalGeneration: "
                           f"{unmapped[:5]}")
    model.config.architectures = ["MT5ForConditionalGeneration"]
    # Otherwise config.json records this machine's download path, and no two
    # validators' directories would hash alike.
    model.config._name_or_path = checkpoint
    model.save_pretrained(dest, safe_serialization=True, max_shard_size="1000GB")
    AutoTokenizer.from_pretrained(tokenizer, cache_dir=cache_dir).save_pretrained(dest)
    return {"checkpoint": checkpoint, "tokenizer": tokenizer, "files": directory_hashes(dest)}
