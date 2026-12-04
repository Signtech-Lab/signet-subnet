"""What the reference trainer reads: its settings and its JSON-lines manifests.

Kept apart from ``signet.model.training`` so that ``signet miner train --help``
and anything else that only needs these does not import torch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Item:
    id: str
    text: str


@dataclass
class TrainConfig:
    steps: int = 20000
    lr: float = 1e-4
    warmup: int = 1000
    weight_decay: float = 0.01
    batch_frames: int = 4000         # total frames per batch, padding included
    max_target_bytes: int = 384
    grad_clip: float = 1.0
    eval_every: int = 1000
    eval_clips: int = 300
    bf16: bool = True                # autocast on CUDA; weights stay float32
    seed: int = 0
    save_dtype: str = "float32"


def read_manifest(path: Path) -> list[Item]:
    items = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        doc = json.loads(line)
        if not isinstance(doc.get("id"), str) or not isinstance(doc.get("text"), str):
            raise ValueError(f"{path}:{number}: each line needs a string id and text")
        items.append(Item(doc["id"], doc["text"]))
    return items
