<p align="center">
  <img src="assets/signet-logo.png" alt="Signet" width="120">
</p>

<h1 align="center">Signet</h1>

**Sign-language translation on Bittensor.** Miners train one fixed American
Sign Language video to English model and submit its weights. Validators run
every submission on the round's evaluation clips, score the English, and give
the round's weight to the best model.

Miners serve nothing. A submission is one weights file, with no code.

## How a round works

- A round is 24 hours, and every round opens at the same UTC time of day. Only the models submitted in a round compete in it.
- Each hotkey submits one weights file per round, and each coldkey through one
  hotkey. Every submission pays a fee in Signet alpha, which is **burned** and
  never refunded.
- After the round closes, validators run every model and score its
  translations with MetricX-24 and chrF.
- The best model wins the round; a tie goes to the earliest submission. A copy
  of another submission or of a past winner scores nothing.
- Each round's winning weights file is public once the round's result is
  published: `signet miner winner` downloads it and checks its hash.
- The owner can blacklist a coldkey. Its hotkeys cannot submit, and validators
  do not evaluate its models in any round whose models became final while it
  was listed.
- The winner holds the miner weight until the next round's result. Part of it
  may be burned (`burn_rate`).

The fee, limits and scoring values are owner settings. The API publishes them
at `/api/v1/settings`, and a change takes effect after at least an hour's
notice.

---

## Miner guide

### Install

```bash
git clone https://github.com/Signtech-Lab/signet-subnet && cd signet-subnet
sudo apt install python3.12 python3.12-venv libegl1 libgles2
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[miner]" -c constraints.txt
```

Keep `-c constraints.txt`: other library versions can compute different
features from the ones validators use. Training wants a CUDA GPU; checking and
submitting a file does not.

### Train

```bash
signet validator extractors --dest ./state/extractors      # pinned feature extractors
signet miner init --out ./init.safetensors                  # optional starting weights
signet miner features --videos ./videos --out ./features --workers 8
signet miner train --init ./init.safetensors --features ./features \
    --train train.jsonl --dev dev.jsonl --out model.safetensors
```

To start from the newest round's winner instead, download it with
`signet miner winner` and pass that file to `--init`.

The model reads features, not video. Extract your training data with
`signet miner features` so you train on the inputs validators compute.
`train.jsonl` and `dev.jsonl` hold one clip per line:
`{"id": "<feature file name>", "text": "<English>"}`.

Any trainer works if its file has exactly the architecture's tensors, listed in
`signet/submission/architectures/signet-shubert-byt5-v1.json`. This repository
ships no weights.

### Submit

```bash
signet miner check --weights model.safetensors
signet miner submit --weights model.safetensors --wallet.name <coldkey> --wallet.hotkey <hotkey>
signet miner status --wallet.name <coldkey> --wallet.hotkey <hotkey>
```

- `check` tells you whether the API will accept the file. `submit` checks
  again before paying anything.
- The fee is burned from alpha staked on your mining hotkey, signed by the
  coldkey that owns it. Use `--stake-from <hotkey>` to burn stake held on
  another of your hotkeys in this subnet.
- If `submit` is interrupted, run it again. It reuses an unused payment and
  resumes the upload.
- The API answers with a receipt signed by its hotkey. Keep your clock in sync
  (NTP): every request is signed with your hotkey.

---

## Validator guide

### Hardware

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA, Ampere or newer, 40 GB VRAM | 48 GB (L40S, RTX 6000 Ada, A6000) or 80 GB (A100, H100) |
| CPU | 8 cores | 16 cores |
| RAM | 64 GB | |
| Disk | 500 GB SSD | |
| Network | 500 Mbit/s down | |

The scorer, MetricX-24 XXL, needs about 26 GB of VRAM in bf16 on its own, so
cards under 40 GB (RTX 3090/4090, A10, L4) and cards without bf16 (V100) cannot
validate. Give the validator its own card. A validator that does not want a GPU
can copy weights instead (below).

### Before you start

- Send the owner your validator hotkey. The API sends models and evaluation
  data only to whitelisted hotkeys; a validator permit alone is not enough.
- Take the API's hotkey (SS58) from the owner's announcement, never from the
  API itself.

### Install and run

```bash
sudo apt install python3.12 python3.12-venv libegl1 libgles2 libgl1
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-validator.lock
pip install -e . --no-deps
signet validator metricx --dest ./state/metricx
signet validator extractors --dest ./state/extractors
signet validator run --netuid <n> --api-hotkey <API SS58> \
    --wallet.name <coldkey> --wallet.hotkey <hotkey>
```

Use Python 3.12 and install exactly the lock file: anything else can change a
score. Run the validator under a process supervisor (in a container without
systemd, `tmux` or `pm2`); `signet validator run --help` lists its options.

Rented GPU images often ship an `/etc/pip.conf` that pins the image's own
torch for every install, a virtual environment's included, and the install
then fails to resolve. Run the two `pip install` lines with
`PIP_CONFIG_FILE=/dev/null` in front.

The validator refuses to start when its scores could differ from the
network's, for example when its MetricX files do not match the owner's pins.
It sets no weights for a round its machine failed to evaluate, and such a
failure is never charged to a miner.

Keep `state/` private: it holds each round's evaluation data and every model's
translations.

### Copying weights (no GPU)

```bash
pip install -e . -c constraints.txt
signet validator copy --netuid <n> --api-hotkey <API SS58> \
    --wallet.name <coldkey> --wallet.hotkey <hotkey>
```

This sets the weights the owner's reference validator decided, after checking
the API hotkey's signature. It needs a validator permit or a whitelist entry,
and nothing else.

### Upgrades

Validators send the spec version with their weights. Upgrade before the first
round of each release.

---

## Commands

| Command | Does |
|---|---|
| `signet miner init` | Build optional starting weights |
| `signet miner features` | Turn videos into the model's input features |
| `signet miner train` | Fine-tune the model on extracted features |
| `signet miner check` | Check a weights file the way the API will |
| `signet miner submit` | Burn the fee, upload, and get a signed receipt |
| `signet miner status` | Show your submission for a round |
| `signet miner winner` | Download a round's winning weights file, verified |
| `signet validator run` | Sync rounds, score them and set weights |
| `signet validator copy` | Set weights from the owner's published decisions |
| `signet validator metricx` | Download and convert MetricX-24 |
| `signet validator extractors` | Download the pinned feature extractors |

`signet <group> <command> --help` shows each command's options.

## Licences and security

Model files are downloaded from their sources under their own terms: SHuBERT
and its DINOv2 extractors (MIT); ByT5, MetricX-24, DINOv2 and MediaPipe
(Apache-2.0). Check the terms of any data you train on.

Report vulnerabilities privately to admin@signtech.ai, not in a public issue.
