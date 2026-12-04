"""The sign encoder: SHuBERT's architecture, without its pretraining heads.

Tensor names match SHuBERT's fairseq checkpoint (``model.`` prefix dropped), so
its weights load directly. Two differences from that checkpoint, neither of
which changes what the network computes: the positional convolution's weight
norm is folded into a plain weight (``weight = g * v / |v|``), and the parts
used only in pretraining (``mask_emb``, the prediction ``heads``, an unused
``layer_norm``) are not part of the model.

The forward pass is fairseq's wav2vec 2.0 ``TransformerEncoder`` with
``layer_norm_first=False``: add the convolutional position embedding, LayerNorm,
then post-LN Transformer layers with exact (erf) GELU. Attention is written out
(scaled query, softmax, weighted sum) so it runs the same kernels everywhere.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from signet.model.config import ENCODER, STREAM_DIMS, EncoderConfig


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, dim // heads, dropout
        self.scaling = self.head_dim ** -0.5
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        batch, length, dim = x.shape

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(batch, length, self.heads, self.head_dim).transpose(1, 2)

        q = split(self.q_proj(x) * self.scaling)
        k, v = split(self.k_proj(x)), split(self.v_proj(x))
        scores = q @ k.transpose(-1, -2)                       # B, H, T, T
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask[:, None, None, :], float("-inf"))
        attn = F.dropout(torch.softmax(scores.float(), dim=-1).type_as(scores),
                         p=self.dropout, training=self.training)
        out = (attn @ v).transpose(1, 2).reshape(batch, length, dim)
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.dropout = cfg.dropout
        self.self_attn = SelfAttention(cfg.dim, cfg.heads, cfg.attention_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(cfg.dim, eps=cfg.layer_norm_eps)
        self.fc1 = nn.Linear(cfg.dim, cfg.ffn_dim)
        self.fc2 = nn.Linear(cfg.ffn_dim, cfg.dim)
        self.final_layer_norm = nn.LayerNorm(cfg.dim, eps=cfg.layer_norm_eps)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        drop = self.dropout if self.training else 0.0
        x = self.self_attn_layer_norm(x + F.dropout(self.self_attn(x, padding_mask), drop,
                                                    self.training))
        hidden = self.fc2(F.gelu(self.fc1(x)))
        return self.final_layer_norm(x + F.dropout(hidden, drop, self.training))


class TransformerEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.cfg = cfg
        self.pos_conv = nn.Conv1d(cfg.dim, cfg.dim, kernel_size=cfg.conv_pos,
                                  padding=cfg.conv_pos // 2, groups=cfg.conv_pos_groups)
        self.layer_norm = nn.LayerNorm(cfg.dim, eps=cfg.layer_norm_eps)
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.layers))

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        if padding_mask is not None:
            x = x.masked_fill(padding_mask[..., None], 0.0)
        conv = self.pos_conv(x.transpose(1, 2))
        if self.cfg.conv_pos % 2 == 0:                          # fairseq's SamePad
            conv = conv[:, :, :-1]
        x = self.layer_norm(x + F.gelu(conv).transpose(1, 2))
        x = F.dropout(x, self.cfg.dropout, self.training)
        for layer in self.layers:
            x = layer(x, padding_mask)
        return x


class SignEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig = ENCODER):
        super().__init__()
        quarter = cfg.intermediate_dim // 4
        eps = cfg.layer_norm_eps
        self.layer_norm_face = nn.LayerNorm(STREAM_DIMS["face"], eps=eps)
        self.layer_norm_lhand = nn.LayerNorm(STREAM_DIMS["left_hand"], eps=eps)
        self.layer_norm_rhand = nn.LayerNorm(STREAM_DIMS["right_hand"], eps=eps)
        self.layer_norm_body = nn.LayerNorm(STREAM_DIMS["body_posture"], eps=eps)
        self.face_proj = nn.Linear(STREAM_DIMS["face"], quarter)
        self.left_hand_proj = nn.Linear(STREAM_DIMS["left_hand"], quarter)
        self.right_hand_proj = nn.Linear(STREAM_DIMS["right_hand"], quarter)
        self.body_posture_proj = nn.Linear(STREAM_DIMS["body_posture"], quarter)
        self.post_extract_proj = nn.Linear(cfg.intermediate_dim, cfg.dim)
        self.encoder = TransformerEncoder(cfg)

    def forward(self, face: torch.Tensor, left_hand: torch.Tensor, right_hand: torch.Tensor,
                body_posture: torch.Tensor,
                padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Each stream is (batch, frames, width); padding_mask is True at padding."""
        x = torch.cat([
            self.face_proj(self.layer_norm_face(face)),
            self.left_hand_proj(self.layer_norm_lhand(left_hand)),
            self.right_hand_proj(self.layer_norm_rhand(right_hand)),
            self.body_posture_proj(self.layer_norm_body(body_posture)),
        ], dim=-1)
        return self.encoder(self.post_extract_proj(x), padding_mask)


def fold_weight_norm(g: torch.Tensor, v: torch.Tensor, dim: int = 2) -> torch.Tensor:
    """``torch.nn.utils.weight_norm``'s weight from its g and v, along ``dim``."""
    others = [d for d in range(v.dim()) if d != dim]
    norm = v.pow(2).sum(dim=others, keepdim=True).sqrt()
    return v * (g / norm)


def init_weights(module: nn.Module) -> None:
    """BERT-style initialisation, as fairseq gives a fresh encoder."""
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv1d):
        std = math.sqrt(4.0 / (module.kernel_size[0] * module.out_channels))
        nn.init.normal_(module.weight, mean=0.0, std=std)
        nn.init.zeros_(module.bias)
