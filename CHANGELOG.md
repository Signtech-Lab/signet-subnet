# Changelog

The number that matters to a miner is the **spec version**, not the package
version. It is committed on chain with every submission, and a validator running
spec *N* will not accept a manifest built for spec *N−1*. A spec bump is
therefore a breaking change by definition: work built against the previous spec
has to be resubmitted, not migrated.

Package version lives in `pyproject.toml`; spec version in `signet/__init__.py`
as `__spec_version__`; the manifest schema in
`constants.MANIFEST_SCHEMA_VERSION`.

## Spec 5 — no parameter cap; a VRAM budget instead

**Breaking for validators.** Minimum GPU goes from 24 GB to **80 GB**. A
validator that provisions less will reject submissions other validators accept,
and the subnet will disagree with itself about the same model.

`R04` is gone. The 2,000,000,000-parameter ceiling made sense when miners chose
their own architectures; it does not now that every miner starts from the same
published base model and competes on training. The cap was forbidding the base
rather than separating good submissions from bad — a LoRA over a 7B base
declared 7B and was rejected before it ran.

Something still has to bound what a validator is asked to run, or one oversized
submission stalls every round on every validator. That bound is now
`SUBMISSION_VRAM_GIB` = 80: the memory a submission is given to load and
translate in.

Two properties make it safe where a bare "whatever fits" would not:

- **It is the same everywhere.** The sandbox caps the process at the budget
  regardless of the card underneath, so a model that loads on an 80 GB A100 and
  one on 2x48 GB get identical allocations. Without that, the verdict would
  depend on the validator's hardware and consensus would split on the same
  submission.
- **Not fitting is the submission's fault.** A model that will not load is `R03`,
  a rejection, not an abstention. If it were infrastructure, submitting one huge
  model would deny the round's emissions to everyone.

Parameters are still counted by traversal and still checked against the
declaration (`R05`). Size is no longer a limit, but an honest statement of what
is being run is worth keeping.

## Spec 4 — video in, English out, nothing else

**Breaking for scoring, not for submissions.** Manifest schema stays 3.0, so no
miner has to resubmit or retrain. But the composite changed, so every score
changes, and validators must upgrade together.

The pose component is gone. A submission could return a 543-landmark keypoint
sequence alongside its translation and earn 0.15 of the composite for it. That
was wrong in three ways:

- **It paid for the means, not the result.** The subnet exists to turn sign video
  into English. Keypoints are how some architectures do that internally; paying
  for them rewarded a particular implementation choice rather than a better
  translation.
- **It taxed the parameter cap.** A miner shipping an estimator to earn the
  component spent cap on it — for a seventh of the score.
- **It made every round slow.** The validator extracted reference keypoints for
  all 300 clips before anything could be scored, which was the longest stage of a
  round by a wide margin.

What changed:

- `S_total = 0.70 × S_translation + 0.30 × S_generalization`. The 0.15 went to
  the two terms that measure translation.
- The contract is `translate(video_path) -> str` (a dict carrying `translation`
  is still accepted). Nothing else is read back.
- `R11` is retired; the pose layout and frame-count gates are gone, as is
  `scoring/pose_metric.py` and the validator's reference-keypoint extraction.
- `signet.pose` remains, and the runtime still ships the MediaPipe bundle — for
  models that use keypoints **internally**, which is their business and is not
  scored. Uni-Sign-style architectures are unaffected and remain competitive.

A test now fails if any document reintroduces a pose component.

## Spec 3 — submissions are models, not containers

**Breaking.** Manifest schema 3.0. A spec-2 manifest does not parse.

The change: miners no longer build or publish a container image. A submission is
a model repository — weights, a `signet_model.py` defining one `Model` class, and
a manifest pinning both by SHA-256. The validator supplies the runtime, mounts
the model read-only, and drives the class with its own runner
(`signet/validator/run_model.py`), which the miner never sees and cannot
influence.

Why: under spec 2 every submission executed code the miner controlled from top
to bottom, and the honest parts of the mechanism — the parameter cap, the
offline guarantee, the determinism fixture — were all enforced against a program
that was free to lie about them. Moving the runtime to the network makes those
properties checkable rather than declared.

What changed with it:

- `ModelRef` replaces `WeightsRef` + `CodeRef`; parameter claims move to a
  separate `declaration` block, so what a miner asserts is stored apart from
  what the validator measured.
- Runtimes are network-supplied and pinned by image digest in
  `constants.RUNTIME_PROFILES`. A submission names a profile; it cannot name an
  image.
- Parameter counting runs inside the runtime by torch traversal, plus content
  sniffing for ONNX and TFLite files a repository ships. Suffixes are the
  miner's to choose, so the file type is read from the bytes.
- Submissions are published to the subnet's own store and fetched over plain
  HTTPS. See `scripts/upload_submission.py`.
- Pose output became optional. It is scored at 0.15 when present and no
  submission is rejected for omitting it.
- `R03` now covers a model that fails to load; the retired `image_reachable`
  gate is gone.

**Mechanism fix: one model earns one rank.** The arena pays `exp(-0.45 x rank)`,
so ranks 1-3 are worth about 75% of the pool against 37% for rank 1 alone. A
miner with three registrations and one model took all three ranks and roughly
doubled their take, funded by everyone who submitted something different.
Nothing checked for it. Because weights here are public, the same play was
available to a stranger who downloaded a leading model and resubmitted it.

Submissions producing byte-identical translations for a round are now collapsed
to the earliest commitment; the rest are rejected `R15`. Judged on behaviour
rather than on weight hashes, because re-padding a file changes every hash and
nothing else. Commitment order decides, so copying a published model earns
nothing and being copied costs the original nothing.

**Validators must upgrade together.** The manifest format is unchanged and no
miner needs to resubmit, so `__spec_version__` is not bumped — but a validator
running the old code will compute different weights for a round containing
duplicates.

**Reproducibility work landed alongside spec 3**, and applies to every round
scored from here on:

- Every round record carries a `scoring_environment` fingerprint — library
  versions, Unicode tables, BLEURT device, and a SHA-256 over the scoring
  sources themselves, which catches edited metric code that still reports stock
  versions.
- All metric values are rounded to `METRIC_DECIMALS` = 6 before being recorded
  or combined.
- `constraints.txt` pins the versions that decide numbers.
- CI runs the suite, the lint, a docs-versus-constants check, and builds the
  network runtime, with actions pinned by commit SHA.
- **The runtime is published by CI, not by hand.** `RUNTIME_PROFILES` had
  shipped holding `sha256:` and sixty-four zeros — a placeholder that reads as a
  real pin. Every rehearsal pointed at a local image through
  `SandboxConfig.image_overrides`, so nothing exercised the constant, and on
  mainnet it would have failed to pull for every submission in every round.
  Three things now stand behind it: the profile is pinned to a real published
  digest; `tests/unit/test_runtime_profiles.py` rejects a placeholder, a tag
  instead of a digest, and a profile name that misdescribes what the image
  installs; and the `runtime-digest` CI job asks the registry, with no
  credentials, whether the image is actually pullable — because a private
  package fails exactly like a missing one, silently, from the validator's side.
  Publishing goes through the `Publish runtime` workflow, which builds from a
  reviewed commit and prints the digest to pin.
- **Every round publishes an audit bundle** (`signet/audit/`). Content-addressed,
  verified by the validator before publishing, and checkable by anyone with
  `scripts/verify_audit_bundle.py` — no corpus, no credentials, no trust in the
  validator. It re-derives each composite from its components, each emission
  weight from the scores and each rejection from a failed gate, which is the one
  check nothing else in the subnet performs. The references are committed as a
  domain-separated Merkle root fixed at draw time, before any submission runs,
  so they cannot be chosen after the outputs are seen; a disclosed reference is
  proved by inclusion, with the clip id bound into the leaf so it cannot be
  moved to another clip.
- `docs/scoring.md` states what is exactly reproducible and what is only bounded,
  rather than claiming byte-identical scores the neural metric cannot deliver.

## Spec 2 — the mechanism gaps

**Breaking.** Three properties the whitepaper claimed were not actually
enforced, and were made real:

- Parameter counting moved inside the artifact, by traversal of what was loaded,
  rather than trusting a declared figure.
- Leadership changes only on a paired bootstrap at p < 0.05, so rank does not
  churn on noise.
- Pose frame count is checked against the clip's native frame count (`R11`).

Also: infrastructure failures abstain the round instead of being charged to the
miner as a rejection. A validator's own broken GPU had been costing miners their
emissions.

## Spec 1 — initial mechanism

Frozen artifacts, offline execution on private held-out footage, on-chain
manifest commitments, the composite score, the grounding gate, and the
qualifying/arena emission split.
