# Reference model

A loader for the network's architecture: the class the network itself drives to
turn a clip into English. Miners do not ship it. A submission is only the
weights file (see `docs/miner.md`); this is here so you can run the same wiring
locally while you train.

```
your-repo/
  signet_model.py        # the class the validator imports (this file)
  model.safetensors      # your weights
  tokenizer.json  ...      # whatever your loader opens
  pose_projection.pt     # required by *this* baseline; see below
```

**This directory contains no weights, and neither does the rest of the
repository.** What you get on clone is the contract and a loader skeleton. The
baseline in `signet_model.py` is wiring (a keypoint branch feeding a seq2seq
decoder) and it will not run until you supply a model: start from a public base
checkpoint (the Uni-Sign and SHuBERT releases in `docs/design.md` are the usual
starting points) and train your own.

That is deliberate. A subnet that shipped a trained model would pay every miner
to submit the same weights, and the one artifact the network exists to produce
would already exist. Your competitive edge is the thing you train.

`pose_projection.pt` is a trained tensor, not a config: it is what maps
keypoints into the decoder's embedding space. The baseline raises rather than
substituting an untrained layer, because an untrained projection decodes noise
that still scores like a submission: a visible failure to load is better than
an invisible failure to mean anything.

When the weights are trained, check them and submit the one file:

```bash
signet miner check --weights ./my-model/model.safetensors
signet miner submit --weights ./my-model/model.safetensors \
    --wallet.name <coldkey> --wallet.hotkey <hotkey>
```

`check` reads only the safetensors header and tells you everything the API
would refuse (a tensor missing, extra, or a different shape from the published
architecture; a dtype, size or parameter count outside the round's limits)
before you pay anything.

The contract, in full, is the class in `signet_model.py`:

| | |
|---|---|
| `__init__(model_dir, seed, device)` | cheap; no loading |
| `load()` | load everything, offline, from `model_dir` |
| `translate(video_path)` | `str`, or `{"translation": str}`, nothing else is read |

Input is raw `.mp4`. Whatever you do inside (keypoint estimation, a video
encoder, an LLM decoder) is yours; the VRAM budget covers what you load, and
the wall-clock budget covers the time you take.
