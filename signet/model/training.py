"""Fine-tuning the architecture on extracted features: the reference trainer.

Miners use it, or their own trainer: only the weights file matters. Input is a
features directory written by ``signet miner features`` and JSON-lines
manifests, one clip per line:

    {"id": "clip-0001", "text": "We're going to talk about painting."}

where ``<features-dir>/<id>.safetensors`` holds that clip's features. Output is
a weights file in the architecture's exact layout, the best on the dev set by
chrF of greedy decodes (the same decoding validators run).
"""

from __future__ import annotations

import logging
import math
import random
import time
from pathlib import Path

import torch

from signet.model.config import STREAMS
from signet.model.recipe import Item, TrainConfig, read_manifest  # noqa: F401
from signet.model.translator import SignTranslator, encode_text, load_weights, save_weights

log = logging.getLogger(__name__)


class FeatureSet:
    """Feature files by id, loaded lazily, with their lengths for batching."""

    def __init__(self, directory: Path, items: list[Item]):
        from safetensors import safe_open

        self.directory, self.items, self.lengths = directory, [], []
        for item in items:
            path = directory / f"{item.id}.safetensors"
            if not path.is_file():
                log.warning("no features for %s; skipped", item.id)
                continue
            with safe_open(str(path), "np") as fh:
                self.lengths.append(fh.get_slice(STREAMS[0]).get_shape()[0])
            self.items.append(item)
        if not self.items:
            raise ValueError(f"no features found in {directory}")

    def load(self, index: int) -> dict[str, torch.Tensor]:
        from signet.features.extract import load

        streams = load(self.directory / f"{self.items[index].id}.safetensors")
        return {k: torch.from_numpy(v.astype("float32")) for k, v in streams.items()}

    def batches(self, batch_frames: int, rng: random.Random) -> list[list[int]]:
        order = sorted(range(len(self.items)), key=lambda i: (self.lengths[i], rng.random()))
        batches, current, longest = [], [], 0
        for i in order:
            longest_next = max(longest, self.lengths[i])
            if current and longest_next * (len(current) + 1) > batch_frames:
                batches.append(current)
                current, longest_next = [], self.lengths[i]
            current.append(i)
            longest = longest_next
        if current:
            batches.append(current)
        rng.shuffle(batches)
        return batches


def collate(examples: list[dict[str, torch.Tensor]]):
    """Pad streams to the longest clip; True in the mask marks padding."""
    longest = max(e[STREAMS[0]].shape[0] for e in examples)
    features = {}
    for stream in STREAMS:
        width = examples[0][stream].shape[1]
        batch = torch.zeros(len(examples), longest, width)
        for i, e in enumerate(examples):
            batch[i, :e[stream].shape[0]] = e[stream]
        features[stream] = batch
    mask = torch.ones(len(examples), longest, dtype=torch.bool)
    for i, e in enumerate(examples):
        mask[i, :e[STREAMS[0]].shape[0]] = False
    return features, mask


def labels_for(texts: list[str], max_bytes: int) -> torch.Tensor:
    ids = [encode_text(t, max_bytes) for t in texts]
    out = torch.full((len(ids), max(len(i) for i in ids)), -100, dtype=torch.long)
    for row, seq in enumerate(ids):
        out[row, :len(seq)] = torch.tensor(seq)
    return out


def evaluate(model: SignTranslator, data: FeatureSet, *, limit: int, max_bytes: int,
             device: str) -> float:
    """chrF of greedy decodes over the first ``limit`` dev clips."""
    from sacrebleu.metrics import CHRF

    model.eval()
    hyps, refs = [], []
    for i in range(min(limit, len(data.items))):
        feats = {k: v[None].to(device) for k, v in data.load(i).items()}
        hyps.append(model.translate(feats, max_bytes=max_bytes))
        refs.append(data.items[i].text)
    model.train()
    return CHRF().corpus_score(hyps, [refs]).score


def train(init: Path, out: Path, features_dir: Path, train_items: list[Item],
          dev_items: list[Item], cfg: TrainConfig, *, device: str | None = None) -> float:
    """Fine-tune from ``init``; write the best model to ``out``; return its dev chrF."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    train_set, dev_set = FeatureSet(features_dir, train_items), FeatureSet(features_dir, dev_items)
    model = load_weights(init, device=device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_at(step: int) -> float:
        if step < cfg.warmup:
            return (step + 1) / cfg.warmup
        progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_at)
    autocast = cfg.bf16 and device.startswith("cuda")
    best, step, started = -1.0, 0, time.monotonic()
    save_dtype = getattr(torch, cfg.save_dtype)
    while step < cfg.steps:
        for batch in train_set.batches(cfg.batch_frames, rng):
            features, mask = collate([train_set.load(i) for i in batch])
            labels = labels_for([train_set.items[i].text for i in batch], cfg.max_target_bytes)
            features = {k: v.to(device) for k, v in features.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
                loss = model(features, labels.to(device), padding_mask=mask.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 50 == 0:
                log.info("step %d loss %.4f lr %.2e (%.0fs)", step, loss.item(),
                         scheduler.get_last_lr()[0], time.monotonic() - started)
            if step % cfg.eval_every == 0 or step == cfg.steps:
                score = evaluate(model, dev_set, limit=cfg.eval_clips,
                                 max_bytes=cfg.max_target_bytes, device=device)
                log.info("step %d dev chrF %.2f (best %.2f)", step, score, best)
                if score > best:
                    best = score
                    save_weights(model, out, dtype=save_dtype)
                    log.info("saved %s", out)
            if step >= cfg.steps:
                break
    return best
