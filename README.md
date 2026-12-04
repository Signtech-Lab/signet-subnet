<p align="center">
  <img src="assets/signet-logo.png" alt="Signet" width="120">
</p>

<h1 align="center">Signet</h1>

**The sign-language translation subnet.** Miners fine-tune one fixed American
Sign Language -> English architecture and submit the weights, one file per
round. Validators run every round's models on the same 30 video clips, score
the English they produce, and give the round's weight to the best one.

Miners serve nothing. There is no endpoint, no uptime component and no latency
in the score. A submission is one `model.safetensors` file of weights, paid for
with an alpha fee that is burned, and acknowledged by a receipt the owner's API signs. It holds
no code: the model definition, the feature extraction and the decoding are the
network's, so the only thing a miner changes is numbers.

---

## Roles

- **Miner.** Extracts features from public sign-language video, fine-tunes the
  architecture, and submits one weights file per round.
  See [docs/miner.md](docs/miner.md).
- **Validator.** Syncs each round's models and evaluation clips from the owner's
  API, checks every signature and hash, runs every model, scores it with
  MetricX-24 and chrF, and sets weights. See [docs/validator.md](docs/validator.md).
- **Owner.** Runs the API (submissions, fees, receipts, evaluation data), sets
  the round settings, and pins MetricX.

## A round

```mermaid
flowchart LR
    A["Round opens<br/>(UTC day)"] --> B["Miners pay the fee<br/>and upload one file"]
    B --> C["Round closes"]
    C --> D["Validators sync models,<br/>then the clips"]
    D --> E["Run every model,<br/>score, pick one winner"]
    E --> F["Set weights"]
```

1. A round is one UTC day. While it is open the API publishes a commitment (a
   hash) to the round's evaluation clips, fixed before the first upload.
2. Each hotkey may submit one weights file per round, and each coldkey through
   one hotkey. Only that round's submissions compete in it.
3. After the round closes, validators download the accepted models. After a
   short sync period the API releases the clips (mp4 video and the English
   reference) to validators only. Validators check them against the commitment
   they recorded during the round.
4. Each validator extracts features from the clips, runs every model within
   `eval_time_limit_seconds` (default 120 s), scores each clip as

   `q = 0.7 x 4 x (25 - MetricX-24) + 0.3 x chrF`

   and averages `q` over the clips. The highest valid score wins. Scores within
   `tie_epsilon` (default 0.05) of the top go to the earliest receipt.
5. The winner gets `1 - burn_rate` of the miner weight and `burn_uid`
   (default 0, the owner's UID) the rest. With no winner, `burn_uid` gets all
   of it.

The full rules are in [docs/protocol.md](docs/protocol.md). The reasoning behind
them is in [docs/design.md](docs/design.md).

---

## Quick start

Every command is `signet`, which the package installs. `signet --help` lists
them, and `signet <group> <command> --help` shows each command's options.

### Miner

```bash
sudo apt install libegl1 libgles2            # MediaPipe needs EGL, even on the CPU
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[miner]" -c constraints.txt

signet validator extractors --dest ./state/extractors
signet miner init --out ./init.safetensors     # optional starting weights
signet miner features --videos ./videos --out ./features --workers 8
signet miner train --init ./init.safetensors \
    --features ./features --train train.jsonl --dev dev.jsonl --out model.safetensors
signet miner check --weights model.safetensors
signet miner submit --weights model.safetensors --wallet.name <w> --wallet.hotkey <h>
```

**This repository ships no weights.** `signet miner init` builds an optional
starting point from published checkpoints; you train the rest. See
[docs/miner.md](docs/miner.md).

### Validator

```bash
sudo apt install libegl1 libgles2
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[validator]" -c constraints.txt
signet validator metricx --dest ./state/metricx
signet validator extractors --dest ./state/extractors
signet validator run --netuid <n> --api-hotkey <API SS58> \
    --wallet.name <w> --wallet.hotkey <h>
```

A validator needs a CUDA GPU with room for MetricX-24 XXL in bf16 (about 26 GB)
plus the 670M-parameter model; a 48 GB card is recommended. **Current status:**
the converted MetricX is not pinned yet, so `signet validator run` refuses to
start. See [docs/validator.md](docs/validator.md).

---

## Layout

```
signet/
  common/      consensus constants and pins, hashing, HTTP, chain access
  submission/  the API's rules: weights-file checks, architecture specs, owner
               settings, the fee and how it is proven, the miner's submit flow
  evaldata/    a round's evaluation data: commitment, bundle and release checks,
               and the validator's sync
  features/    video in, features out: decoding, MediaPipe landmarks, crops, DINOv2
  model/       the fixed architecture, starting-weights builder, reference trainer, and
               the runtime validators use
  evaluation/  scoring a round: weights checks, inference and time limit, gates,
               MetricX-24 and chrF, the winner and the weight vector
  cli.py       the `signet` command
neurons/       the validator loop (`signet validator run`)
scripts/       one script per command; the CLI dispatches to them
docs/          miner, validator, protocol, design
```

The base install (`pip install -e .`) is three small packages. `common`,
`submission`, `evaldata`, the CLI and the validator loop import no tensor, vision
or video stack at module load, so a miner can check and submit a file without
torch. `tests/unit/test_layering.py` enforces that. Feature extraction, training and
scoring are extras: `scoring`, `model`, `features`, `metricx`, `r2`, and the
role bundles `miner` and `validator`.

## Commands

| Command | For | Does |
|---|---|---|
| `signet miner init` | miner | Build optional starting weights from SHuBERT and ByT5 |
| `signet miner features` | miner | Turn sign videos into the model's input features |
| `signet miner train` | miner | Fine-tune the architecture on extracted features |
| `signet miner check` | miner | Check a weights file the way the API will |
| `signet miner submit` | miner | Pay the fee, upload, and get a signed receipt |
| `signet miner status` | miner | Show your submission for a round |
| `signet validator run` | validator | Sync rounds, score them and set weights |
| `signet validator copy` | validator | Set weights from the owner's published decisions, without scoring |
| `signet validator sync` | validator | Fetch each round's models and evaluation data, verified |
| `signet validator score` | validator | Run and score one synced round, and pick the winner |
| `signet validator metricx` | validator | Download MetricX-24 and convert it to safetensors |
| `signet validator extractors` | miner, validator | Download the pinned feature extractor files |
| `signet owner settings` | owner | Show or change the API's settings |
| `signet owner spec` | owner | Derive an architecture spec from a checkpoint |

## Tests

```bash
make test
```

`tests/unit/test_docs_consistency.py` checks that the numbers the docs quote are
the ones in `signet/common/constants.py` and the settings defaults, and that no
document still describes a removed mechanism. `tests/unit/test_cli.py` checks
that every `signet` command and flag the docs use exists.

---

## Changes and security

The **spec version** (`__spec_version__` in `signet/__init__.py`, currently 9)
is what validators must agree on; validators send it with their weights. Breaking
changes and the reasons for them are in [CHANGELOG.md](CHANGELOG.md).

Settings (the fee, accepted architectures, size limits, the scoring and metric
values and the evaluation data) change without a release, on the owner's
dashboard page, with at least an hour's notice. The API publishes
every version it has had at `/api/v1/settings/history`, and each round is scored
with the version in force when it opened.

Report vulnerabilities per [SECURITY.md](SECURITY.md), not in a public issue.
[CONTRIBUTING.md](CONTRIBUTING.md) covers what review looks for.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists the models, datasets and
packages Signet depends on and their terms.
