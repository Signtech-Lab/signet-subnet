"""The full model: features in, English out. Building, loading, decoding, training loss.

``SignTranslator`` = ``SignEncoder`` -> ``adapter`` -> ByT5-Base. Its tensor
names are the architecture's spec: ``sign.*``, ``adapter.*`` and ``t5.*``,
except that ByT5's encoder and decoder token embeddings are the same tensor as
``t5.shared.weight`` and are stored once, under that name.

Validators build the model on the meta device and take every tensor from the
miner's file (``load_weights``): nothing is initialised and nothing is left at
a default. A file that is not exactly the spec's tensors is refused.

Decoding is greedy, batch 1, one byte per step with the decoder's key/value
cache, and stops at the end token, at ``max_bytes`` bytes or at ``deadline``,
whichever comes first.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from pathlib import Path

import torch
from torch import nn

from signet.model.config import (
    ARCH_ID,
    BYT5_BASE,
    BYTE_OFFSET,
    DESCRIPTION,
    ENCODER,
    EOS_ID,
    PAD_ID,
    STREAMS,
)
from signet.model.sign_encoder import EncoderConfig, SignEncoder, init_weights

#: State-dict names that alias ``t5.shared.weight`` and are not stored.
ALIASES: dict[str, str] = {
    "t5.encoder.embed_tokens.weight": "t5.shared.weight",
    "t5.decoder.embed_tokens.weight": "t5.shared.weight",
}


def _t5_config(t5: Mapping):
    from transformers import T5Config

    return T5Config(**t5)


class SignTranslator(nn.Module):
    """The architecture. The configs default to the network's; smaller ones are
    for tests only, and their weights files are not this architecture's."""

    def __init__(self, encoder: EncoderConfig = ENCODER, t5: Mapping = BYT5_BASE):
        super().__init__()
        from transformers import T5ForConditionalGeneration

        self.sign = SignEncoder(encoder)
        self.adapter = nn.Linear(encoder.dim, t5["d_model"])
        self.t5 = T5ForConditionalGeneration(_t5_config(t5))

    # ---------------------------------------------------------------- weights

    def spec_shapes(self) -> dict[str, tuple[int, ...]]:
        """Every stored tensor's name and shape: the architecture's spec."""
        return {name: tuple(t.shape) for name, t in self.state_dict().items()
                if name not in ALIASES}

    def stored_state(self) -> dict[str, torch.Tensor]:
        """The tensors a weights file holds, contiguous, aliases dropped."""
        return {name: t.detach().contiguous() for name, t in self.state_dict().items()
                if name not in ALIASES}

    def init_fresh(self, seed: int = 0) -> None:
        """Random weights (for tests and from-scratch training)."""
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        try:
            self.sign.apply(init_weights)
            init_weights(self.adapter)
            self.t5.init_weights()
        finally:
            torch.random.set_rng_state(generator_state)

    # ----------------------------------------------------------------- forward

    def encode(self, features: Mapping[str, torch.Tensor],
               padding_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """ByT5 encoder states and attention mask for a batch of feature streams."""
        x = self.sign(*(features[s] for s in STREAMS), padding_mask=padding_mask)
        x = self.adapter(x)
        if padding_mask is None:
            mask = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
        else:
            mask = (~padding_mask).long()
        states = self.t5.encoder(inputs_embeds=x, attention_mask=mask).last_hidden_state
        return states, mask

    def forward(self, features: Mapping[str, torch.Tensor], labels: torch.Tensor,
                padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Teacher-forced cross-entropy; labels padded with -100."""
        from transformers.modeling_outputs import BaseModelOutput

        states, mask = self.encode(features, padding_mask)
        out = self.t5(encoder_outputs=BaseModelOutput(last_hidden_state=states),
                      attention_mask=mask, labels=labels, use_cache=False)
        return out.loss

    @torch.no_grad()
    def translate(self, features: Mapping[str, torch.Tensor], *, max_bytes: int,
                  deadline: float = float("inf"),
                  clock: Callable[[], float] = time.monotonic) -> str:
        """Greedy decoding of one clip (each stream (1, frames, width))."""
        from transformers.modeling_outputs import BaseModelOutput

        states, mask = self.encode(features)
        encoder_outputs = BaseModelOutput(last_hidden_state=states)
        device = states.device
        token = torch.tensor([[PAD_ID]], device=device)        # decoder start
        past = _empty_cache()
        out = bytearray()
        for _ in range(max_bytes + 8):
            if len(out) >= max_bytes or clock() > deadline:
                break
            step = self.t5(encoder_outputs=encoder_outputs, attention_mask=mask,
                           decoder_input_ids=token, past_key_values=past, use_cache=True)
            past = step.past_key_values
            next_id = int(torch.argmax(step.logits[0, -1]).item())
            # Any token that is not a byte ends the translation, not only EOS:
            # otherwise a model could spend decoding steps (and the validator's
            # time limit) on tokens that never reach its output, and tune its
            # run time to the limit so fast and slow validators disagree. With
            # this, every step adds a byte, so a slow model is a long one.
            if not BYTE_OFFSET <= next_id < BYTE_OFFSET + 256:
                break
            out.append(next_id - BYTE_OFFSET)
            token = torch.tensor([[next_id]], device=device)
        return bytes(out[:max_bytes]).decode("utf-8", errors="ignore")


def _empty_cache():
    """A fresh decoder key/value cache (legacy tuples are deprecated)."""
    try:
        from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    except ImportError:                                         # pragma: no cover
        return None
    return EncoderDecoderCache(DynamicCache(), DynamicCache())


def encode_text(text: str, max_bytes: int | None = None) -> list[int]:
    """ByT5 token ids of an English sentence, ending in the end token."""
    raw = text.encode("utf-8")
    if max_bytes is not None:
        raw = raw[:max_bytes]
    return [b + BYTE_OFFSET for b in raw] + [EOS_ID]


def build(device: str | torch.device = "meta", *, encoder: EncoderConfig = ENCODER,
          t5: Mapping = BYT5_BASE) -> SignTranslator:
    """The model with no weights in it (meta) or with untouched default ones."""
    with torch.device(device):
        return SignTranslator(encoder, t5)


def spec():
    """The architecture spec, derived from the model definition itself."""
    from signet.submission.architecture import ArchitectureSpec

    shapes = build("meta").spec_shapes()
    return ArchitectureSpec(ARCH_ID, DESCRIPTION, tuple(sorted(shapes.items())))


class WeightsError(ValueError):
    """A weights file that is not this architecture's."""


def load_weights(path: Path, device: str | torch.device = "cpu", *,
                 encoder: EncoderConfig = ENCODER, t5: Mapping = BYT5_BASE) -> SignTranslator:
    """Build the model straight from a weights file, every tensor as float32."""
    from safetensors.torch import load_file

    model = build("meta", encoder=encoder, t5=t5)
    expected = model.spec_shapes()
    state = load_file(str(path), device=str(device))
    names = set(state)
    if names != set(expected):
        missing, extra = sorted(set(expected) - names), sorted(names - set(expected))
        raise WeightsError(f"tensors missing {missing[:3]}, unexpected {extra[:3]}")
    for name, tensor in state.items():
        if tuple(tensor.shape) != expected[name]:
            raise WeightsError(f"{name}: shape {tuple(tensor.shape)}, expected {expected[name]}")
        if not tensor.is_floating_point():
            raise WeightsError(f"{name}: dtype {tensor.dtype}")
    full = {name: t.to(torch.float32) for name, t in state.items()}
    for alias, source in ALIASES.items():
        full[alias] = full[source]
    model.load_state_dict(full, strict=True, assign=True)
    model.t5.encoder.embed_tokens = model.t5.shared
    model.t5.decoder.embed_tokens = model.t5.shared
    return model.eval()


def save_weights(model: SignTranslator, path: Path, dtype: torch.dtype = torch.float32) -> Path:
    """Write the model as a weights file the network accepts."""
    from safetensors.torch import save_file

    state = {name: t.to(dtype).cpu() for name, t in model.stored_state().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    # One metadata key: more are written in an order that changes between runs.
    save_file(state, str(path), metadata={"format": "pt"})
    return path
