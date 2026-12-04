"""Starting weights for miners, from SHuBERT's encoder and Google's ByT5-Base.

    signet miner init --out ./init.safetensors

Optional: the network never reads this file. It saves a miner from training
670M parameters from nothing, by putting two published checkpoints, both pinned
by revision and SHA-256, into the architecture's exact layout:

* SHuBERT's pretrained encoder (``checkpoint_836_400000.pt``, MIT), a fairseq
  training pickle. Read with ``signet.common.torch_checkpoint`` so nothing in it
  runs; its positional convolution's weight norm is folded into one weight and
  its pretraining-only tensors are left out.
* ByT5-Base (``pytorch_model.bin``, Apache-2.0), a plain state dict, read with
  ``torch.load(weights_only=True)``.

The adapter between them is initialised from a fixed seed, so everyone who runs
this gets the same bytes. The result has never seen a translation; fine-tune it
with ``signet miner train``.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import torch

from signet.model.config import ARCH_ID
from signet.model.sign_encoder import fold_weight_norm, init_weights

log = logging.getLogger(__name__)

SHUBERT_REPO = "ShesterG/SHuBERT"
SHUBERT_REVISION = "578a0233e770c8ce4dc75d859b91fdea7c34f5aa"
SHUBERT_FILE = "models/checkpoint_836_400000.pt"
SHUBERT_SHA256 = "9087f47602401c07c44a9c70164ca1387373938ac4642149126a43e61c20cd7d"

BYT5_REPO = "google/byt5-base"
BYT5_REVISION = "92d8c008d55cf7c254915bac165171dfe6c20c44"
BYT5_FILE = "pytorch_model.bin"
BYT5_SHA256 = "268bdbac27c1fdb14abc20774c765f3a6fc15e6c3e67f6811f0dc8183a23bbd6"

ADAPTER_SEED = 0

#: SHuBERT tensors that exist only for pretraining.
_PRETRAINING_ONLY = ("mask_emb", "heads.", "layer_norm.weight", "layer_norm.bias")


class PretrainedError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(cache_dir: str | None = None) -> tuple[Path, Path]:
    """Download both checkpoints (pinned revisions) and check their SHA-256."""
    from huggingface_hub import hf_hub_download

    paths = []
    for repo, revision, filename, sha in ((SHUBERT_REPO, SHUBERT_REVISION, SHUBERT_FILE, SHUBERT_SHA256),
                                          (BYT5_REPO, BYT5_REVISION, BYT5_FILE, BYT5_SHA256)):
        path = Path(hf_hub_download(repo, filename, revision=revision, cache_dir=cache_dir))
        if _sha256(path) != sha:
            raise PretrainedError(f"{repo}/{filename} is not the pinned file")
        paths.append(path)
    return paths[0], paths[1]


def shubert_tensors(path: Path) -> dict[str, torch.Tensor]:
    """The sign encoder's tensors (``sign.`` names) from SHuBERT's checkpoint."""
    from signet.common.torch_checkpoint import load, tensors

    found = tensors(load(path).get("model", {}))
    state: dict[str, torch.Tensor] = {}
    for name, tensor in found.items():
        if name.startswith(_PRETRAINING_ONLY) or name.startswith("encoder.pos_conv.0.weight_"):
            continue
        state["sign." + name.replace("encoder.pos_conv.0.", "encoder.pos_conv.")] = tensor.float()
    try:
        g = found["encoder.pos_conv.0.weight_g"].float()
        v = found["encoder.pos_conv.0.weight_v"].float()
    except KeyError:
        raise PretrainedError(f"{path} is not a SHuBERT checkpoint") from None
    # In float64, rounded once: a float32 sum of squares can come out a bit
    # different on a CPU that orders the sum differently, and the file should
    # hash the same wherever it is built.
    state["sign.encoder.pos_conv.weight"] = fold_weight_norm(g.double(), v.double(), dim=2).float()
    return state


def byt5_tensors(path: Path) -> dict[str, torch.Tensor]:
    from signet.model.translator import ALIASES

    raw = torch.load(path, map_location="cpu", weights_only=True)
    return {"t5." + name: t.float() for name, t in raw.items() if "t5." + name not in ALIASES}


def build(shubert: Path, byt5: Path, out: Path) -> dict:
    """Write the starting weights file; return its id, parameter count and SHA-256."""
    from signet.model import translator as T

    expected = T.build("meta").spec_shapes()
    state = {**shubert_tensors(shubert), **byt5_tensors(byt5)}
    adapter = torch.nn.Linear(*reversed(expected["adapter.weight"]))
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(ADAPTER_SEED)
    try:
        init_weights(adapter)
    finally:
        torch.random.set_rng_state(generator_state)
    state["adapter.weight"], state["adapter.bias"] = adapter.weight.detach(), adapter.bias.detach()

    missing, extra = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    if missing or extra:
        raise PretrainedError(f"the weights would miss {missing[:5]} and carry extra {extra[:5]}")
    for name, tensor in state.items():
        if tuple(tensor.shape) != expected[name]:
            raise PretrainedError(f"{name}: {tuple(tensor.shape)}, the spec says {expected[name]}")

    from safetensors.torch import save_file

    out.parent.mkdir(parents=True, exist_ok=True)
    # One metadata key only: safetensors writes metadata from a hash map whose
    # order changes between runs, and the file's SHA-256 must not.
    save_file({k: state[k].contiguous() for k in sorted(state)}, str(out),
              metadata={"format": "pt"})
    return {"architecture": ARCH_ID, "path": str(out),
            "parameters": sum(t.numel() for t in state.values()), "sha256": _sha256(out)}
