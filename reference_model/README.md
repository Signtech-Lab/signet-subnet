# Reference model

What a miner publishes: one repository holding weights, the loader below, and
nothing else. There is nothing to build — the validator runs your model in the
environment named by your manifest (`runtime/<profile>/`).

```
your-repo/
  signet_model.py        # the class the validator imports (this file)
  model.safetensors      # your weights
  tokenizer.json  …      # whatever your loader opens
  pose_projection.pt     # required by *this* baseline; see below
```

**This directory contains no weights, and neither does the rest of the
repository.** What you get on clone is the contract and a loader skeleton. The
baseline in `signet_model.py` is wiring — a keypoint branch feeding a seq2seq
decoder — and it will not run until you supply a model: start from a public base
checkpoint (the Uni-Sign and SHuBERT releases in `docs/design.md` are the usual
starting points) and train your own.

That is deliberate. A subnet that shipped a trained model would pay every miner
to submit the same weights, and the one artifact the network exists to produce
would already exist. Your competitive edge is the thing you train.

`pose_projection.pt` is a trained tensor, not a config: it is what maps
keypoints into the decoder's embedding space. The baseline raises rather than
substituting an untrained layer, because an untrained projection decodes noise
that still scores like a submission — a visible failure to load is better than
an invisible failure to mean anything.

Upload the finished repository to the subnet's store and commit the manifest it
prints:

```bash
export SIGNET_R2_ACCESS_KEY_ID=... SIGNET_R2_SECRET_ACCESS_KEY=... \
       SIGNET_R2_ENDPOINT=https://<account>.r2.cloudflarestorage.com
python scripts/upload_submission.py --model-dir ./my-model \
    --prefix <your-hotkey>/asl --revision v1 \
    --total-parameters <n> --architecture-family <family> --base-model <base>

python neurons/miner.py --manifest manifest.json \
    --manifest-uri https://models.signtech.ai/<your-hotkey>/asl/v1/manifest.json --dry-run
```

`--dry-run` runs every check the validator runs at admission — declared files
present and hashed, entry module among them, runtime offered by the network,
parameter declaration well-formed — and prints the commitment payload. It costs
a second; a rejected submission costs a round.

The contract, in full, is the class in `signet_model.py`:

| | |
|---|---|
| `__init__(model_dir, seed, device)` | cheap; no loading |
| `load()` | load everything, offline, from `model_dir` |
| `translate(video_path)` | `str`, or `{"translation": str}` — nothing else is read |

Input is raw `.mp4`. Whatever you do inside — keypoint estimation, a video
encoder, an LLM decoder — is yours; the VRAM budget covers what you load, and
the wall-clock budget covers the time you take.
