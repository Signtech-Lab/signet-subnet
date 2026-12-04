"""How a validator runs ``signet-shubert-byt5-v1`` models on a round's clips.

``prepare(clips, workdir)`` runs once per round, before the first model and
outside every time limit: it checks the extractor files against their pins,
turns each clip into features (cached under ``workdir``, reused when the same
clip is evaluated again), and builds the model skeleton. ``load(weights)``
then fills a skeleton from one miner's file, and ``translate`` decodes one clip
from its cached features.

Settings, from the environment so the runtime factory takes no arguments:

* ``SIGNET_EXTRACTORS_DIR``: where `signet validator extractors` wrote the
  extractor files (default ``./state/extractors``).
* ``SIGNET_DEVICE``: ``cuda`` (default when a GPU is present) or ``cpu``.
  Validators run on a GPU; the CPU is for tests and miners' local checks.

Inference is float32 with TF32 off and deterministic kernels, batch 1, greedy.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from pathlib import Path

from signet.evaluation.inference import Clip, ValidatorFault

log = logging.getLogger(__name__)


def _device() -> str:
    import torch

    wanted = os.environ.get("SIGNET_DEVICE")
    if wanted:
        return wanted
    return "cuda" if torch.cuda.is_available() else "cpu"


class Runtime:
    def __init__(self, extractors_dir: Path | None = None, device: str | None = None):
        self.extractors_dir = Path(extractors_dir or os.environ.get("SIGNET_EXTRACTORS_DIR",
                                                                    "state/extractors"))
        self.device = device or _device()
        self.features: dict[int, dict] = {}

    def prepare(self, clips: Sequence[Clip], workdir: Path) -> None:
        import torch

        from signet.evaluation.metricx import deterministic_torch
        from signet.features import extract
        from signet.model import translator  # noqa: F401 - import transformers now, untimed

        deterministic_torch()
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValidatorFault("SIGNET_DEVICE asks for CUDA and there is no GPU")
        pairs = [(clip.path, workdir / f"{clip.index:04d}.safetensors") for clip in clips]
        with extract.Extractor(self.extractors_dir, device=self.device) as extractor:
            extract.extract_many(extractor, pairs, progress=lambda done, total: log.info(
                "features: %d of %d clips", done, total))
        self.features = {}
        for clip, (_, path) in zip(clips, pairs, strict=True):
            streams = extract.load(path)
            self.features[clip.index] = {
                name: torch.from_numpy(values.astype("float32"))[None].to(self.device)
                for name, values in streams.items()}
        translator.build("meta")                    # warm the module graph
        log.info("features ready for %d clips on %s", len(self.features), self.device)

    def load(self, weights: Path) -> _Translator:
        from signet.model.translator import load_weights

        return _Translator(load_weights(weights, device=self.device), self.features)


class _Translator:
    def __init__(self, model, features: dict[int, dict]):
        self.model, self.features = model, features

    def translate(self, clip: Clip, *, max_bytes: int, deadline: float) -> str:
        return self.model.translate(self.features[clip.index], max_bytes=max_bytes,
                                    deadline=deadline)

    def close(self) -> None:
        import gc

        import torch

        self.model = None
        # A model can sit in a reference cycle (the first one of a round does),
        # and its GPU memory is only released once the cycle is collected.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
