"""DINOv2 ViT-S/14 with four register tokens: the face and hand feature extractors.

Written out rather than taken from torch.hub (which runs code fetched at call
time) or transformers (whose tensor names differ from the checkpoints). Tensor
names match DINOv2's own ``backbone`` state dict, so SHuBERT's fine-tuned face
and hand checkpoints load as they are. ``forward`` returns the normalised class
token (384 values), which is what ``DinoVisionTransformer.forward`` returns with
its identity head. Inputs are 224 x 224, so the 257 position embeddings are used
as stored, never interpolated.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

DIM, DEPTH, HEADS, PATCH, REGISTERS, IMAGE = 384, 12, 6, 14, 4, 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, DIM * 3)
        self.proj = nn.Linear(DIM, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        head_dim = DIM // HEADS
        qkv = self.qkv(x).reshape(batch, tokens, 3, HEADS, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * head_dim ** -0.5, qkv[1], qkv[2]
        attn = torch.softmax(q @ k.transpose(-2, -1), dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(batch, tokens, DIM))


class _LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(DIM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(DIM, DIM * 4)
        self.fc2 = nn.Linear(DIM * 4, DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM, eps=1e-6)
        self.attn = _Attention()
        self.ls1 = _LayerScale()
        self.norm2 = nn.LayerNorm(DIM, eps=1e-6)
        self.mlp = _Mlp()
        self.ls2 = _LayerScale()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class _PatchEmbed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, DIM, kernel_size=PATCH, stride=PATCH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class Dinov2Small(nn.Module):
    def __init__(self):
        super().__init__()
        patches = (IMAGE // PATCH) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, patches + 1, DIM))
        self.register_tokens = nn.Parameter(torch.zeros(1, REGISTERS, DIM))
        self.patch_embed = _PatchEmbed()
        self.blocks = nn.ModuleList(_Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(DIM, eps=1e-6)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """(batch, 3, 224, 224), ImageNet-normalised -> (batch, 384)."""
        x = self.patch_embed(images)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        x = torch.cat([x[:, :1], self.register_tokens.expand(x.shape[0], -1, -1), x[:, 1:]], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


def tensor_names() -> set[str]:
    return set(Dinov2Small().state_dict())


def load(path: Path, device: str | torch.device = "cpu") -> Dinov2Small:
    from safetensors.torch import load_file

    model = Dinov2Small()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device).eval()


def from_teacher_checkpoint(tree: dict) -> dict[str, torch.Tensor]:
    """The backbone tensors of a DINOv2 training checkpoint (SHuBERT's .pth)."""
    from signet.common.torch_checkpoint import tensors

    found = {name[len("teacher.backbone."):]: t.float().contiguous()
             for name, t in tensors(tree).items() if name.startswith("teacher.backbone.")}
    wanted = tensor_names()
    state = {name: t for name, t in found.items() if name in wanted}
    missing = wanted - set(state)
    if missing:
        raise ValueError(f"the checkpoint lacks {sorted(missing)[:3]}")
    return state
