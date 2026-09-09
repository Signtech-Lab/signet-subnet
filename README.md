<p align="center">
  <img src="assets/signet-logo.png" alt="Signet" width="120">
</p>

<h1 align="center">Signet</h1>

**The sign-language translation subnet.** Miners train American Sign Language ->
English models and publish frozen artifacts. Validators execute those artifacts
themselves (offline, with networking disabled, on private footage that has never
been published) and score the English they produce.

Miners serve nothing. There is no endpoint, no uptime component, and no latency
in the score. A submission is a model (weights and the class that loads them)
and one digest on chain. The validator supplies the environment it runs in.

---

## How a round works

```mermaid
flowchart TD
    A["Miner trains a model<br/>on its own hardware"] --> B["Uploads weights and signet_model.py<br/>to the subnet store"]
    B --> C["Commits one manifest digest on chain"]
    C --> D["Validator freezes commitments<br/>at round open"]
    D --> E["Draws 300 private clips and commits<br/>the references before anything runs"]
    E --> F["Fetches the model and verifies<br/>every file against its declared SHA-256"]
    F --> G["Runs it in a sandbox:<br/>no network, 40 GiB on one GPU"]
    G --> H["Raw mp4 in, one English sentence per clip out"]
    H --> I["Scores 0.70 translation + 0.30 generalization"]
    I --> J{"Grounding gate:<br/>canary chrF ratio >= 1.25"}
    J -->|below the floor| K["Rejected, R14, earns nothing"]
    J -->|at or above| L["Ranked, emissions computed"]
    L --> M["Publishes the round record and<br/>an audit bundle anyone can verify"]
    M --> N["Sets weights on chain"]
```

The miner does no work after step three. There is no endpoint to keep up, and
nothing about the submission changes between the commitment and the score.

## Why it is built this way

Sign-language translation is unsolved, and the reason is measurement as much as
modelling. Every public benchmark ships its own test set, so any lab that wants
a good number can fit to it. The best published result on one public benchmark is 22.1
BLEU-4; the same class of system scores 6.8 on real broadcast footage. A subnet
that scored on downloadable references would pay emissions for lookup.

So Signet scores on a private corpus it owns, rotates every round, and never
publishes. Three mechanisms do the work:

**Frozen artifacts, executed by the validator.** Because the validator runs the
model rather than querying it, memorisation is visible, scoring is reproducible,
and proxying to a frontier API is impossible rather than discouraged: the
sandbox has no network interface.

**The grounding ratio.** A model that ignores the video and emits fluent
in-register English still earns metric credit, because sign-language corpora
share heavy n-gram scaffolding. So every submission is scored twice: against the
true references, and against a *derangement* of those same references. The
second number is what the register alone is worth. The ratio is the part
attributable to reading the video, and a submission that cannot beat its own
language prior on unseen conditions is rejected outright.

**Grounding and generalization kept separate.** A memorised model and a model
that is strong but phrases things in a different idiom both show a depressed
canary score. They are different failures. The memorised one also collapses its
grounding ratio; the broadly-trained one does not. So grounding is an absolute
gate and generalization is a graded component. Merging them would zero exactly
the miners this subnet exists to attract.

---

## Layout

```
signet/
  common/      protocol constants, schemas, hashing, commitments, chain access
  pose/        a keypoint extractor the runtime ships for models that want one
  scoring/     metrics, grounding, gates, aggregation, emissions, duplicates
  holdout/     private corpus selection and rotation
  validator/   fetch, verify, execute, score
  miner/       build and commit a submission
neurons/       miner.py and validator.py entrypoints
runtime/       the environments submissions execute in, pinned by lock digest
reference_model/  a loader skeleton to fork; ships no weights
docs/          architecture, miner, validator, scoring, design (the full design document)
```

The base install is three small packages. `common`, `scoring`, `holdout` and
`miner` import no tensor, vision or video stack, so a miner can build and check
a submission (and anyone can re-score a published round) without torch. That
layering is enforced by `tests/unit/test_layering.py`, not merely documented.

---

## Quick start

### Miner

```bash
pip install -e .
python neurons/miner.py --manifest manifest.json \
    --manifest-uri https://models.signtech.ai/<hotkey>/asl/v1/manifest.json --dry-run
```

`--dry-run` runs every check the validator will run at admission and prints the
commitment payload. It costs a second; a rejected submission costs a round.

There is nothing to build. Publish one repository holding your weights and a
`signet_model.py` implementing `load()` and `translate()`; the validator runs it
in the network's own runtime. Fork `reference_model/` for the contract:

it is a loader skeleton, not a model. **This repository ships no weights.** You
start from a public base model and train your own; see
[docs/miner.md](docs/miner.md).

See [docs/miner.md](docs/miner.md).

### Validator

```bash
sudo apt install bubblewrap ffmpeg   # the sandbox; there is no container runtime
pip install -e ".[validator]"
make runtime                         # provision the environment submissions run in
python neurons/validator.py --netuid <n> --once
```

A validator needs one GPU of 40 GiB or more per submission it scores at a time,
a kernel that permits unprivileged user namespaces, and a copy of the held-out
corpus.
That is a real cost, and it is the price of nobody having to be trusted for the
subnet's central claim to hold. See [docs/validator.md](docs/validator.md).

---

## Submission contract

| | |
|---|---|
| Model | Uploaded to the subnet's store under `<prefix>/<revision>/`, public to read, every file pinned by **SHA-256** |
| Loader | `signet_model.py` exposing `load()` and `translate(video_path)`; the module is declared and hashed like the weights |
| Runtime | One of the network's published environments, named in the manifest. Miners build no images |
| Manifest | One JSON document; its digest is what goes on chain |
| Input | Raw `.mp4`, handed to `translate()` one clip at a time |
| Output | English text per clip. Nothing else |
| Budget | 40 GiB of VRAM on one GPU. Every miner starts from the same published base, so there is no parameter ceiling: what bounds a submission is fitting in the memory every validator provides |
| Budget | <= 8 s compute per second of video, after a 900 s load allowance |
| Network | None |

Pose is optional and earns its component when present. What a model does
internally (pose estimation, a video encoder, an LLM decoder) is unconstrained;
the input is always raw video.

---

## Scoring

```
S_total = 0.70 x S_translation + 0.30 x S_generalization
```

zeroed if the canary grounding ratio falls below the calibrated floor.

`S_translation` is 0.50 BLEURT + 0.30 chrF + 0.20 BLEU over the studio,
broadcast and conversational slices. BLEU carries the lowest weight because it
saturates in the studio condition and does not measure what the product needs.
The canary slice is excluded: including it would let a strong in-domain model
average away exactly the collapse the canary exists to detect.

Full specification in [docs/scoring.md](docs/scoring.md). The complete architecture, market and economic design document (the basis of the whitepaper) is [docs/design.md](docs/design.md).

---

## Scripts

| Script | For | Does |
|---|---|---|
| `scripts/provision_runtime.py` | validator | Provisions the environment submissions execute in, and verifies it against the pinned lock (`make runtime`) |
| `scripts/fetch_models.sh` | miner | MediaPipe Holistic bundle, for running the reference model locally |
| `scripts/build_corpus_index.py` | owner | Builds the held-out index from clips + a translations TSV, and reports whether the corpus can actually supply a legal round |
| `scripts/local_eval.py` | miner | Runs the network's own scoring over clips you control: well-formedness and your grounding ratio |

`local_eval.py` is the one worth running before every commit. It cannot tell you
your real score, because the network scores on private footage under harder
conditions. It can tell you whether you would be **rejected**, which is the
difference between placing badly and earning nothing.

---

## Tests

```bash
make test
```

Three tiers beyond the unit tests, because the interesting properties are not
arithmetic:

- `tests/adversarial/`: one test per way a miner could earn emissions without
  building a better model, each asserting the mechanism that stops it. A failure
  here is an open exploit.
- `tests/reproducibility/`: a round must replay identically months later. Clip
  draw, derangement, canonical digests and the bootstrap are all pinned.
- `tests/unit/test_layering.py`: the dependency layering above, enforced by
  making torch, MediaPipe and numpy unimportable.
- `tests/unit/test_docs_consistency.py`: every threshold quoted in prose is
  asserted against `constants.py`. A miner reads the docs before spending a week
  of compute; prose that has drifted from the code is a wrong rule, not a typo.

CI additionally builds the network runtime and confirms the runner imports
inside it with no network, because a runtime that no longer builds is discovered
at the worst possible moment. Actions are pinned by commit SHA and the scoring
stack by [constraints.txt](constraints.txt).

---

## Auditing a round

Every round publishes a content-addressed audit bundle beside its record. Check
one without a corpus, credentials, or any trust in the validator that wrote it:

```bash
python3 scripts/verify_audit_bundle.py round_000004.bundle.json
```

It re-derives every composite score from its components, every emission weight
from the scores, and every rejection from a failed gate, then recomputes the
root over the contents. The references are committed as a Merkle root fixed
before any submission runs, so a validator cannot choose them after seeing the
outputs; when a clip rotates out of the pool, an inclusion proof shows the
reference used was the committed one. See [docs/validator.md](docs/validator.md).

---

## Changes and security

The **spec version** is what a miner needs to track: it is committed on chain
with every submission, and a validator running one spec rejects manifests built
for another. Breaking changes and the reasoning behind them are in
[CHANGELOG.md](CHANGELOG.md).

The sandbox is the trust boundary: validators execute anonymous code on their
own hardware. Report anything that escapes it, or that earns a score it did not
earn, per [SECURITY.md](SECURITY.md) rather than in a public issue.

Operator runbooks live in [docs/operations/](docs/operations/): running a
validator, responding to an incident, and publishing a runtime.

[CONTRIBUTING.md](CONTRIBUTING.md) covers what review looks for.
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) records what the runtime
redistributes and under which terms.

