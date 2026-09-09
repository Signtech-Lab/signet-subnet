"""The baseline model.

**This is the file you replace.** A submission is a model repository: weights,
this file, and a manifest pointing at both. There is no image to build: the
validator supplies the runtime and drives your class with its own runner.

The contract is one class:

    class Model:
        def __init__(self, model_dir, seed, device)   # nothing heavy here
        def load(self)                                # load everything, once
        def translate(video_path) -> str | dict       # one clip -> English

``translate`` returns the English: a string, or a dict with ``translation``.
Nothing else is read back. This baseline works internally on keypoints, which is
a choice about architecture and not a requirement: a video encoder reading
frames directly is equally valid, and neither is scored for how it works.

The reference architecture is the pose branch: whole-body keypoints into a
seq2seq decoder. It leads the downloadable field on public benchmarks, the
artifact is around 1.2 GB, and inference cost is dominated by keypoint
extraction rather than by a vision transformer over every frame.

Three things worth knowing before you swap the model in, each of which costs a
round to learn otherwise:

* Anything stochastic must derive from ``seed``. The validator runs a fixture
  twice and compares bytes; greedy or fixed-beam decoding is the simple path.
* Everything must be loadable offline from ``model_dir``. The sandbox has no
  network interface, so a call to the Hub at run time is an R07 rejection.
* Count what you actually load, including any frozen backbone and any keypoint
  estimator you ship, and declare that number. The validator loads your model
  in the runtime and counts by traversal; a disagreement beyond 2% is R05.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class Model:
    """Wraps a sign-language translation model behind one method."""

    #: Frames fed to the model per clip. Clips run 2-30 seconds, so a cap keeps
    #: the sequence bounded without dropping the short end.
    MAX_FRAMES = 256

    def __init__(self, model_dir: str | Path, seed: int = 42, device: str = "cuda"):
        self.model_dir = Path(model_dir)
        self.seed = seed
        self.device = device
        self._model = None
        self._tokenizer = None
        self._extractor = None
        self._proj = None

    # -- loading ------------------------------------------------------------

    def load(self) -> None:
        """Load everything inference uses, once.

        The validator calls this before counting parameters by traversal, so
        anything a clip will need must exist after it returns.
        """
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        from signet.pose.extract import HolisticExtractor

        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(self.model_dir), torch_dtype=torch.float32
        )
        has_cuda = torch.cuda.is_available() and str(self.device).startswith("cuda")
        self._model = model.eval().to(self.device if has_cuda else "cpu")

        # The runtime supplies the Holistic bundle; this uses it rather than
        # shipping a second copy, which would count against the parameter cap.
        self._extractor = HolisticExtractor()

        self._proj = self._build_projection()

    def _build_projection(self):
        """The pose-to-embedding projection.

        Loaded from ``pose_projection.pt`` beside the decoder weights when the
        repository ships one. Without it the baseline still runs (determin-
        istically, from the declared seed) but decodes from an untrained
        projection, and says so.
        """
        import torch

        from signet.pose.layout import BODY_HAND_LANDMARKS

        in_features = len(BODY_HAND_LANDMARKS) * 2
        out_features = self._model.get_input_embeddings().weight.shape[1]
        layer = torch.nn.Linear(in_features, out_features)

        path = self.model_dir / "pose_projection.pt"
        if path.is_file():
            layer.load_state_dict(torch.load(path, map_location="cpu"))
        else:
            print(
                "pose_projection.pt not found; using an untrained projection "
                "seeded from the declared seed",
                flush=True,
            )
            generator = torch.Generator().manual_seed(self.seed)
            with torch.no_grad():
                layer.weight.copy_(
                    torch.randn(layer.weight.shape, generator=generator)
                    * (1.0 / in_features**0.5)
                )
                layer.bias.zero_()
        return layer.to(self._model.device)

    # -- inference ----------------------------------------------------------

    def _features(self, pose: np.ndarray) -> np.ndarray:
        """Turn contract-layout pose into model input.

        Body-frame normalisation: translate so mid-shoulder is the origin and
        scale by shoulder width, which makes the features independent of where
        the signer sits in frame and how large they appear. Without it the model
        fits the framing of its training corpus and collapses on the canary
        slice, where framing is deliberately different.
        """
        from signet.pose.layout import (
            BODY_HAND_LANDMARKS,
            POSE_LEFT_SHOULDER,
            POSE_RIGHT_SHOULDER,
            X,
            Y,
        )

        frames = pose
        if frames.shape[0] > self.MAX_FRAMES:
            idx = np.linspace(0, frames.shape[0] - 1, self.MAX_FRAMES).round().astype(int)
            frames = frames[idx]

        joints = np.asarray(BODY_HAND_LANDMARKS)
        xy = frames[:, joints][..., [X, Y]].astype(np.float32)

        left = frames[:, POSE_LEFT_SHOULDER, [X, Y]]
        right = frames[:, POSE_RIGHT_SHOULDER, [X, Y]]
        centre = ((left + right) / 2.0)[:, None, :]
        width = np.linalg.norm(left - right, axis=-1)[:, None, None]
        # A frame with no detected shoulders would divide by zero and poison the
        # whole sequence with NaN, which decodes as garbage rather than as an error.
        width = np.where(width < 1e-6, 1.0, width)

        return (xy - centre) / width

    def translate(self, video_path: str) -> str:
        """One clip to one English sentence.

        Deterministic by construction: greedy/fixed-beam decoding, no sampling,
        no dropout. Two runs at the same seed produce the same bytes.
        """
        self.load()

        import torch

        pose = self._extractor.extract(video_path)
        features = self._features(pose)
        inputs = torch.from_numpy(features).unsqueeze(0).to(self._proj.weight.device)

        with torch.no_grad():
            batch, frames, joints, coords = inputs.shape
            embeds = self._proj(inputs.reshape(batch, frames, joints * coords))
            ids = self._model.generate(
                inputs_embeds=embeds,
                max_new_tokens=64,
                num_beams=4,
                do_sample=False,
                early_stopping=True,
            )
        text = self._tokenizer.decode(ids[0], skip_special_tokens=True).strip()

        return text
