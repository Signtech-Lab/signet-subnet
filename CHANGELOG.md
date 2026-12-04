# Changelog

The number that matters is the **spec version**, not the package version. It is
`__spec_version__` in `signet/__init__.py`, and validators send it as the version
key with their weights. Every validator must run the same rules to pick the same
winner, so a spec bump is a breaking change by definition: validators upgrade
before the round it applies to, and miners train against the architecture and
scoring it names.

Package version lives in `pyproject.toml`. Entries below Spec 9 describe
mechanisms that have since been removed; they are kept as history.

## Spec 9: one fixed architecture, MetricX-24, one winner per round

**Breaking for everyone.** The evaluation side is rebuilt around the owner's API
and one architecture the network fixes. Nothing a miner submitted under spec 8
can be scored under spec 9.

**One architecture, run by the network's code.** Every submission is weights for
`signet-shubert-byt5-v1`: a SHuBERT-style sign encoder (DINOv2 face and hand
features plus upper-body pose, 12 post-LN layers at 768) feeding ByT5-Base
through a linear adapter. 670,159,900 parameters in 468 stored tensors; the spec
is `signet/submission/architectures/signet-shubert-byt5-v1.json`. Validators
build the model themselves (`signet.model`), load the miner's file strictly as
float32, and decode greedily, batch 1, up to `max_translation_bytes`. No miner
code runs anywhere, so there is no sandbox, no runtime environment to provision
and nothing to isolate.

**Features are the network's.** `signet.features` turns a clip into the model's
input: 15 fps, at most 600 frames, MediaPipe pose, hand and face landmarkers in
IMAGE mode on the CPU, SHuBERT-style 224-pixel crops through DINOv2 ViT-S/14,
normalised pose, stored as float16. The five extractor files are pinned in
`FEATURE_FILES_SHA256` and downloaded with `signet validator extractors`.
Validators extract once per round from the clips; miners run the same code on
their training video with `signet miner features`.

**Starting weights and training.** `signet miner init` optionally builds
starting weights deterministically from SHuBERT's pretrained encoder and
ByT5-Base (both pinned by revision and SHA-256) and a seeded adapter.
`signet miner train` is a reference fine-tuning loop on extracted features.
Validators need no reference model and never read this file.

**Evaluation data from the owner's API.** Each round is evaluated on clips the owner
chooses. The API publishes a commitment to them while
the round is open, and releases a signed bundle of the clips and their English
to validators after the close and a sync period. `signet validator sync` checks
the release signature, the commitment it recorded during the round, the
manifest, every clip and the whole bundle. A round whose data is never released
is void and changes no weights.

**Scoring.** Per clip,
`q = SCORE_W_METRICX x 4 x (25 - MetricX-24) + SCORE_W_CHRF x chrF`, with
MetricX-24 hybrid XXL in bf16, reference only. Clip gates (empty, too short, too
long, a looped phrase) score 0; a model with the same output on too many clips is
out. A model's score is its mean `q`, rounded. Before any model runs,
duplicates within the round and past rounds' winners (same file or same content
hash), files off the spec and non-finite values are ruled out. Each
model has a wall-clock limit for loading plus every clip; feature extraction is
outside it. Failures of the validator's own machine abstain the round instead of
charging the miner.

**One winner per round.** The highest valid score wins; scores within the tie
epsilon go to the earliest receipt. The winner gets `1 - burn_rate` of the miner
weight and `burn_uid` (the owner's UID, checked against the metagraph before any
weight is sent) the rest, or all of it with no winner. Only the round's own
submissions compete.

**Every tunable value is an owner setting.** The time limit, translation cap,
metric weight, gates, minimum winning score, tie epsilon, burn rate and burn
UID, the decimal places, the largest weight magnitude, the Unicode version, the
MetricX checkpoint, tokenizer, input length and file pins, chrF's parameters,
and the evaluation data (dataset, splits, pool hash, clip count and filters,
commit lead, release delay, decision margin, void deadline, bundle size and
link lifetimes) are fields of the API's settings (`signet-settings/3`),
changed on the dashboard's owner page. The version in force when a round opens
is frozen for it, signed by the API (`signet-round-settings/1`), and checked
against the bounds by every validator; the owner's job prepares the round's
clips with the same version. Version 1 documents read as the defaults; version 2
documents drop their fee accounts and read every later field at its default.
Only the round length, the feature extractors' pins and the formula stay
constants. Validators still set no weights when `burn_uid` is not the subnet
owner's UID.

**The fee is burned.** A miner pays by burning `fee_alpha_rao` of its coldkey's
alpha with `burn_alpha` (from the mining hotkey's stake by default,
`--stake-from` for another), and the API proves it from the extrinsic's
`AlphaBurned` events. Nobody receives the fee, the owner holds no fee account,
and `fee_hotkey`/`fee_coldkey` are gone from the settings.

**Validator whitelist.** A round's models and its evaluation bundle go only to
hotkeys on the owner's whitelist (managed on the dashboard, `/owner/validators`)
and to admin hotkeys; anyone else gets `403 not_whitelisted`. A permit alone no
longer downloads anything. Decisions for copying validators go to whitelisted
hotkeys and permit holders.

**The validator loop.** `signet validator run` syncs, scores the newest synced
round, and sets weights from the newest non-void result, re-setting them every
`--weights-interval` blocks and between models of a long evaluation. A round
that fails here is retried and passed by the next one; a stale result (a
non-void round missed) sets nothing; older rounds' models and clips are
deleted; nothing a pass runs into ends the process. It refuses to start
without a pinned MetricX (`signet validator metricx`), the pinned extractor
files (and a MediaPipe that starts), and a CUDA GPU. `METRICX_FILES_SHA256` is
empty in this release, so no validator can score until the owner pins it.

**Past winners are one signed list.** With each round's models the API sends
`signet-past-winners/1`: every earlier round's winner, file hash and content
hash, per the reference validator's decisions published before the round's
models were final. Every validator rules out resubmitted winners against it,
instead of against its own history, so validators that missed a round still
agree. Only the reference validator (`--publish-results`) catches up missed
rounds (`--catch-up`).

**Hardening from the pre-launch review.** A safetensors header built to crash
the parser (huge integers, deep nesting, non-string dtypes) is a `bad_header`,
and metadata is capped at 4 KiB. The API pins each upload's ETag at completion
and copies only that object (`changed_after_completion` otherwise), decides
every upload before the release (`not_checked`, `check_failed`), and serves a
round's models from two minutes after the completion deadline. The miner CLI
pays on its own `--network`, never the API's, and stops offering a payment the
API refused for good. Validator downloads are `https` only, and API network
errors are `ApiError("unreachable")`, never a crash. Signed requests may be up
to 30 s ahead of the API's clock (the SDK default was 2 s).

**Scoring hardening from the model-pipeline review.** Two clip rules close
measured ways to score without translating. An output containing MetricX's own
input labels (`source:`, `candidate:`, `reference:`) scores 0
(`metric_labels`): appending `reference: <itself>` raised a poor translation by
about 11 points on MetricX-24 Large. An output must score higher against its own
reference than against each of `grounding_distractors` (new setting, default 3,
0 = off) other clips' references, or the clip scores 0 (`not_grounded`): a
fluent generic sentence beat topical but wrong translations by about 16 points
before this. Decoding stops at the first token that is not a byte, so run time
follows output length and cannot be tuned to the limit. Weights are checked as
float32: an F64 value beyond float32's range is non-finite, and a magnitude
above `max_abs_weight` (default 10,000) or a subnormal is `extreme_weights`; `signet
miner check` now reads the values too. Validators abstain unless Python's
Unicode is the round's `unicode_version` (Python 3.12's by default). A NaN from MetricX counts as 25.
`max_translation_bytes` is capped at 512 so MetricX always sees the reference.
Feature extraction runs with TF32 off for miners too. The features extra
depends on `opencv-contrib-python` (what MediaPipe requires) rather than a
second, headless OpenCV. A safetensors header with a string that is not
Unicode is refused at upload, as the loader would refuse it.

**Copying validators.** `signet validator copy` sets weights from round
decisions the owner's reference validator publishes (`--publish-results`),
signed by the API hotkey; it needs the base install only, no GPU. The API takes
summaries only from `SIGNET_REFERENCE_VALIDATORS` and whitelisted hotkeys the
owner allowed to publish, and checks them against the round's accepted models
and signed burn rate and burn UID.

**Install.** Extras are now `scoring`, `model`, `features`, `metricx`, `r2`,
`miner`, `validator` and `dev`. Validators install with
`pip install -e ".[validator]" -c constraints.txt`.

**Removed:** on-chain manifest commitments; miners shipping code or containers;
runtime profiles and `signet validator provision`; the sandbox executor; the
private held-out corpus, its canary slice and the grounding-ratio gate; the
BLEURT/chrF/BLEU composite with its translation and generalization terms; the
paired-bootstrap leadership rule; the 25% qualifying pool and 75% top-10
emissions; published audit bundles (`signet audit verify`) and incident records;
`reference_model/` and `signet.pose`; `signet miner eval`,
`signet validator rehearse`, `signet validator corpus` and `signet owner pool`;
the VRAM budget and wall-clock ratio constants.

**Why.** With a fixed architecture, nothing executable comes from a miner, and
every model costs a validator the same bounded time. MetricX-24 replaces BLEURT because it was
trained to punish empty, unrelated and repeated output and runs on a reference
without a source text; chrF stays in the score as a second, non-learned signal.
A private corpus was not available; the honest limits of scoring on public data
are stated in `docs/design.md` and `docs/protocol.md`.

## Submissions go through the owner's API

Not a spec bump yet: the evaluation side still reads on-chain manifests and is
rebuilt next. This changes how a miner submits.

**A submission is one `model.safetensors` and nothing else.** Weights for an
architecture the network publishes, checked against its tensor spec
(`signet/submission/architectures/`). No loader, config or tokenizer is accepted
from a miner, so a submission cannot carry code.

**Submitting is one command.** `signet miner submit` checks the file, pays the
round's fee, uploads through a credential that can write one object key, and
returns a receipt signed by the API's hotkey. `signet miner check` runs the API's
file checks locally, and `signet miner status` shows a submission with its
receipt verified.

**Each hotkey submits once per round, each coldkey through one hotkey.** Rounds
are UTC days. The fee is Signet alpha transferred (`transfer_stake`) to the
owner's fee coldkey on the fee hotkey, proven from the extrinsic's events, and
never refunded. A payment is saved locally the moment it is final and reused if
the run is interrupted, so nobody pays twice.

**The owner changes settings without a release.** Fee, architectures, dtypes,
size and parameter limits and the evaluation time limit are versioned documents
the API keeps forever; a change takes effect after an hour's notice
(`signet owner settings`). `signet owner spec` derives an architecture spec from
a reference checkpoint.

**Removed:** `signet miner grant`, `fetch`, `upload` and `commit`, the sealed
upload-grant service (`signet owner grants`, `signet/grants/`), and the on-chain
manifest commit. The SDK floor is now `bittensor>=11.1.0,<12`.

## Four things that only a live chain could show

Not a spec change. The previous pass verified the v11 call surface by reading the
SDK; this one ran the miner and owner paths against a real chain and the real
store. Everything below was invisible to the suite and fatal in use.

**Every round died on its first call.** `fetch_metagraph` built a `stake` float
per neuron with `float(n.total_stake)`, and `total_stake` is a `Balance`, which
defines no `__float__`. So a validator raised `TypeError` before reading a single
commitment. The obvious repair is `.tao`, and it is also wrong: a neuron's stake
is denominated in the subnet's alpha and `Balance.tao` raises `UnitMismatchError`
for alpha, so the natural fix swaps one crash for another. Nothing read the field:
it and `is_validator` are gone, and `NeuronView` now carries what is used.

**Every miner collecting a grant got HTTP 403 on a public object.** The store is
behind Cloudflare, which rejects the default `Python-urllib` user agent while
answering curl and httpx normally. The weight fetcher already sent one; the grant
fetch and the runtime provisioner did not. It reads exactly like a permissions
problem, so the reader goes looking at bucket policy for something that is not
about access at all, and no double reproduces it. Outbound HTTP now goes through
`signet.common.http`, which is one function with the header on it.

**The CLI replaced every error message with a traceback and exited 0.**
`SystemExit.code` is whatever was raised, and every script here reports a fatal
error as `raise SystemExit("message")`, so `int(code)` raised `ValueError` on the
message the user needed. The three cases are now separate: an int is a status,
`None` is success, anything else is a message to print before exiting non-zero.

**A submission is attributed to the hotkey on the commitment, not to the uid's
current holder** (from the previous pass, now confirmed against live data): the
two agreed on every record read, which is why nothing would have noticed the day
they stopped.

Also: `--help` renders each script's docstring, so a `Usage:` line reading
`python scripts/x.py` was shown to someone who had just typed `signet ...`.
Together with the "re-provision with ..." errors, thirteen files named a path
that exists only in a git checkout. All of them now name the command, and the
dispatch table is the only place those paths live.

What the run confirms working end to end, on chain and against the store: a
hotkey-signed commitment (billed to the owning coldkey, which is how the runtime's
fee filter treats `set_commitment`), reading it back and decoding it, the grant
service minting and sealing, the miner opening the seal, and the credential
writing its own prefix while being refused the bucket root, another miner's
prefix, and the grant mailbox.

## Nothing answers a failure with a plausible number

Not a spec change. No constant, formula or threshold moves. This is an end-to-end
audit of the paths that had no test able to run them, and everything it found was
the same shape: code that reported success, or a reasonable-looking value, when
what had actually happened was a failure.

**The upload-grant service could never have run.** Both halves of it were written
against the v8 SDK. `SubtensorChain` called `subtensor.metagraph()` and
`subtensor.get_commitment()`, and `request_upload_grant.py` called
`bt.subtensor()`, `bt.wallet()` and `subtensor.commit()`. None of those exist on
the v11 `Subtensor` the subnet pins, and every unit test passed, because the
service was only ever exercised through in-memory doubles. A double proves the
policy is right; it cannot prove the SDK call is real.

Both now read and write through `signet.common.chain`, the one module that knows
the SDK's shape: `fetch_commitments` for the raw payloads a grant request needs,
`write_raw_commitment` for the write a manifest commitment already used. One
commitment slot per hotkey, one implementation of each direction.
`test_chain.py` now checks those names against the installed SDK and the fields
the metagraph reader takes off a commitment, and refuses a second module that
imports bittensor directly.

**The v11 rewrite is now verified against the SDK and the chain, not just against
its own tests.** Composing `Commitments.set_commitment` against finney's live
metadata confirms the hand-built payload encodes correctly (pallet 18, call 0,
the bytes in a `Raw<len>` variant), and pins down `MAX_RAW_FIELD_BYTES`: `Raw128`
encodes, `Raw129` does not exist, so 128 is the codec's ceiling rather than a
budget somebody chose. `submit_call` defaults to the coldkey, so `signer="hotkey"`
is required and real; `SetWeights`, `execute`, `Wallet` and `Subtensor.block` all
match how they are called.

Reading a real metagraph (netuid 3, which uses commitments) corrected one thing
the tests could not: **a submission is attributed to the hotkey on the commitment
record, not to whoever holds its uid.** The record names the account that signed
the write. Resolving the uid against the neuron list instead credits the current
holder of that slot, so a uid recycled between the two reads pays a stranger for
another miner's model. Unrevealed commit-reveal payloads are now skipped rather
than parsed as malformed, and a failed write reports the chain's decoded error
instead of a status line that usually says only "Extrinsic failed".

**What a submission may import is now written down.** The sandbox binds the
`signet` package read-only and puts it on the path, so submissions import from
it, and the reference model does. That made it an interface, and it went
undocumented for three specs. `signet.pose.layout.SCORED_LANDMARKS` was renamed
to `BODY_HAND_LANDMARKS`; the published reference model kept importing the old
name; nothing failed at the rename. It failed on a validator, at round time, as
an `ImportError` the round scored **R03, "model did not load"**: a rejection that
reads as the miner shipping a broken model, for a rename on our side, and one
the miner cannot reproduce. The surface is listed in `docs/miner.md` and pinned
by `tests/unit/test_submission_api.py`.

**Six silent fallbacks, each replaced with the fault it was hiding.** An
unreadable file under a staged model returned "not a model file" and contributed
zero parameters, which surfaced as the miner misdeclaring (R05). `seed_everything`
passed over a missing numpy or torch, leaving the RNG unseeded, which surfaces as
the miner being nondeterministic (R06). `_interpreter_binds` returned no binds
when it could not read `pyvenv.cfg`, reproducing the exact `execvp: No such file
or directory` it exists to prevent. The grant service read a chain error as
"nobody asked for a grant" and a credential error as "no grant published yet",
the second of which would re-mint every pass and invalidate the credential a
miner was uploading with. Each of the six has a test that fails when the fallback
is put back.

**The VRAM budget was checked against the card's size, never against what was
free.** A 47 GiB card fits a 40 GiB budget with the other 7 GiB held by another
process, and the first submission to use what the protocol promised it OOMs
part-way through its own `load()`: which the round scores as R03, the miner
shipping a model that does not load, for memory the miner never had. The margin
is thinner than it looks: on a 47.4 GiB card one unrelated 3.6 GiB job leaves 43
GiB free, so a second small tenant is all it takes to put the promised 40 GiB out
of reach. `cap_vram` now checks free memory alongside size and raises
the infrastructure fault before applying the cap, so the validator abstains
instead of rejecting somebody. `docs/validator.md` says the card has to be free
rather than merely large enough.

**The miner guide told you to export credentials nobody gives you.** It opened
with `export SIGNET_R2_ACCESS_KEY_ID=...` and explained only further down that
write access comes from a grant, so a reader following the page in order set three
variables by hand and uploaded with an invalid credential. A grant is a temporary
credential: without `SIGNET_R2_SESSION_TOKEN` it is not a smaller credential but
an invalid one, and the store answers with `InvalidAccessKeyId` or
`SignatureDoesNotMatch`, neither of which names the missing piece while the three
variables that are set look complete. The grant now comes first, all four
variables are named, and `signet miner upload` reads the store's refusal and says
what it probably means, but only when the evidence is there: with the token set it
reports the error as itself rather than sending the reader after the wrong cause.

**Two of four abstention paths left no record.** `docs/validator.md` says
"publish the incident every time, including when the cause is embarrassing", and
`publish_incident`'s own docstring says "written for every abstention". A chain
read that failed, and any unforeseen exception, only logged: so in the public
history those rounds were indistinguishable from the validator having been
switched off, and the gap sat exactly where the causes nobody predicted are. All
four now file one, under the category naming the layer that failed, and the six
categories are documented next to the runbook that reads them. A round the
validator could not number still writes nothing, because an incident named for a
round that does not exist collides with the next attempt: that case is logged and
documented as the one exception.

**Documentation checks stopped at `*.md`.** They scanned `docs/` and the README
only, so `runtime/README.md`, `CONTRIBUTING.md`, `THIRD_PARTY_NOTICES.md` and the
reference model's README were never checked, and prose inside the code was never
checked at all: `rehearse_round.py` described itself as pulling a container image
for three specs after the container was gone. The scan now covers every markdown
file except this one, plus every module and script docstring, and it verifies that
cited paths exist. Four documents told readers to run `python scripts/....py`
around the CLI; CI did the same in two steps. Both now run what the docs say.

## Upload grants: write access without anyone issuing a key

Not a spec change. No constant, formula or threshold moves, and a validator
needs no upgrade: this is how a miner gets permission to upload, which the
protocol never described.

Until now somebody created R2 credentials by hand and sent them out of band. It
does not scale past a handful of miners, it leaves a standing secret in a chat
log, and a bucket-scoped key lets its holder overwrite another miner's revision,
so the thing being handed out was more access than the job needs.

The mechanism is subnet 3's (Teutonic), with one simplification. A miner commits
an X25519 public key on chain. The grant service reads it, mints a credential
scoped to that hotkey's prefix and expiring in six hours, seals it to the
committed key, and publishes the ciphertext in the same public bucket the models
are read from. The miner fetches it over plain HTTPS and opens it.

Two properties make that work without a service anyone authenticates to. The
chain is the request channel, and a commitment is an extrinsic signed by the
hotkey, so the request is already authenticated: Teutonic also signs the payload,
which we do not need because we read commitments from the chain's own
hotkey-keyed map rather than from a relayed event. And the mailbox needs no
access control, because the grant is sealed to a key only the requester holds.
The service listens on no port and needs no inbound rule.

The sealing is X25519, HKDF-SHA256 and ChaCha20-Poly1305 over canonical JSON,
built from pycryptodome, which arrives with bittensor. No new dependency in the
environment that computes scores.

Three properties are tested by breaking them: a grant scoped to a shared prefix
instead of the hotkey's own fails four tests, serving a deregistered hotkey fails
one, and a grant sealed to one miner cannot be opened by another. The Cloudflare
request body is tested for the prefix restriction specifically, because without
it every grant is write access to the whole store, and its error path is tested
for not echoing a response body from a call that carries the management token.

Also: `upload_submission.py` now passes a session token, which a temporary
credential has and a long-lived key does not.

## Spec 8 - a runtime that can load current models, and rounds that use the whole box

**Breaking for validators.** A new runtime profile is offered and becomes the
default, so a validator on spec 7 rejects any submission naming it. No miner
resubmits: the older profile is still offered and still works.

**torch2.4-transformers4.44 could not load the models miners are training.**
transformers 4.44 raises ImportError on `Qwen3VLForConditionalGeneration`, so a
Qwen3-VL submission was unscoreable rather than merely slow, and the same is true
of anything newer than mid-2024. `torch2.14-transformers5.16` is added alongside
it: torch 2.14, transformers 5.16.1, and torchvision, which the Qwen3-VL video
processor refuses to start without. Verified by loading the dense and MoE Qwen3-VL
classes and LLaVA-NeXT-Video inside it. The old profile stays offered; a miner
who wants it names it.

**A round now scores submissions concurrently, one per GPU.** Execution is what a
round costs: model load, a two-run determinism fixture and 300 clips run into
minutes per submission, while scoring the output takes seconds. A validator with
four cards previously used one and left three idle. Measured on the reference
box, four sandboxes running at once, each seeing exactly one card: 2.5 seconds
against 10 serial.

Nothing about the result changes, and that is tested rather than asserted. The
same round scored on one slot and on four produces the same record: same scores,
same weights, same leader, same corpus commitment. Scores are put back in hotkey
order on the score's own hotkey rather than by position, an abstention names the
first failure in hotkey order rather than whichever slot lost the race, and the
metric calls are serialised behind a lock because BLEURT is one cached CUDA model
and a consensus number is not the place to assume a torch module is safe to drive
from several threads. Serialising it costs seconds against minutes.

Two things had to be fixed for it to be safe:

The artifact cache is keyed by the model, not the miner, so two hotkeys
submitting the same model resolve to the same directory. That is not an edge
case, it is the duplicate submission the R15 rule exists for. Concurrent
downloads would have interleaved into the same files, the hash check would then
have failed, and *both* miners would have been rejected for a race inside the
validator. Downloads are now serialised per cache entry.

`--relock` built an environment and never fetched its pinned assets, leaving one
that failed its own `--check`. It fetches them now.

## Spec 7: the VRAM budget is enforced, and says how many cards

**Breaking for validators.** The budget goes from 80 GiB to **40 GiB on exactly
one GPU**. Manifest schema stays 3.0 and no miner resubmits, but every validator
must upgrade together and most will need to change nothing but the code: a
single 48 GB card now satisfies the network, where 80 GB did not.

Spec 5 introduced the budget with this claim: "The sandbox caps the process at
the budget regardless of the card underneath, so a model that loads on an 80 GB
A100 and one on 2x48 GB get identical allocations." **That was not true.**
`cap_vram` read `get_device_properties(0)`, capped device 0 only, and returned
the string `"budget 80 GiB >= device 47 GiB; no cap applied"` when the budget
exceeded the card: which on the reference 4x48 GB host meant no cap at all.

Measured, on that host, from inside the sandbox: the process saw **189 GiB**
against a declared budget of 80. With the budget set to 1 GiB to make the shape
visible, `cuda:0` refused a 2 GiB allocation and `cuda:1`, `cuda:2` and `cuda:3`
each allowed it. So the same submission was given 189 GiB on a four-card
validator and exactly 80 on an A100: the precise consensus split the budget was
introduced to prevent, announced in a diagnostic string nobody reads.

Two changes fix it, and the second is the part that is easy to miss.

**The cap applies to every visible device, and refuses when it cannot.** No
branch of `cap_vram` returns a note any more; every failure raises a runtime
fault, which is infrastructure-classified, so a validator that cannot enforce
the allocation abstains rather than charging a miner. A card smaller than the
budget is such a failure.

**The allocation includes a device count.** A total alone does not define one: a
model that loads in 40 GiB on one card may not load in the same total spread
across two, so a validator free to choose the shape splits consensus on shape
after the total is agreed. `SUBMISSION_GPU_COUNT` = 1 fixes it, the sandbox
exposes exactly that many, and the runner refuses to start if it sees a different
number. `SandboxConfig.gpu_devices` still chooses *which* cards; it can no longer
choose how many.

Why 40 and not 80: 80 was not enforceable on a single card anyone owns, and the
alternative (spreading it) is the shape problem above. 40 GiB is one real card,
and it admits the entire measured field: the 8B video-LLM loads at 16.90 GiB and
the 7B at 14.57. It excludes 30B-class inference at 59.04 GiB, which nothing in
the reproducible results needs.

The gain for operators is not only correctness. One card per submission means a
four-card host scores **four submissions at once**, and throughput is what
actually bounds a round: at 64 submissions the slowest measured pipeline costs
111 hours sequentially and does not fit a 24 h round at all.

## Spec 6: no container runtime

**Breaking for validators, not for submissions.** Manifest schema stays 3.0 and
profile names are unchanged, so no miner resubmits or retrains. Validators must
upgrade together: a spec-5 validator pulls an image that no longer exists, and a
spec-6 one provisions an environment a spec-5 checkout does not describe.

Docker is gone. A submission is isolated with kernel namespaces directly (`bwrap` for the filesystem and the network, `unshare` for a size-capped scratch)
and the runtime it executes in is a provisioned Python environment rather than a
pulled image.

Every guarantee the container flags carried has a replacement, and each one was
measured rather than assumed:

| was | is now |
|---|---|
| `--network none` | a network namespace from `unshare --net`: no interface to route on |
| `--read-only` plus mounts | a minimal root built from `/usr`; the host is *absent* |
| `--cap-drop ALL` | bubblewrap's default: no capabilities at exec |
| `--security-opt no-new-privileges` | bubblewrap always sets `PR_SET_NO_NEW_PRIVS` |
| `--gpus all` | `--dev-bind` of the NVIDIA nodes and `/sys/module/nvidia*` |
| `--memory` | `RLIMIT_DATA`, which CUDA's device mappings survive and `RLIMIT_AS` does not |
| `--cpus` | `taskset` affinity over a fixed CPU list |
| `--tmpfs /tmp:size=` | a tmpfs sized inside an unprivileged user namespace |
| `--user <uid:gid>` | the namespace's mapped root, which *is* that uid on disk |

The network namespace comes from the launcher rather than from bubblewrap, which
needs one capability fewer: bubblewrap brings loopback *up* when it unshares the
network itself and that requires `CAP_NET_ADMIN` inside the namespace, while
`unshare --net` requires none and leaves loopback down, which is what an offline
sandbox wants anyway.

**A validator needs unprivileged user namespaces permitted, and on Ubuntu 24.04
they are not by default.** Measured on a 24.04 host with
`kernel.apparmor_restrict_unprivileged_userns=1` and no bubblewrap AppArmor
profile loaded: `unshare --user --map-root-user` cannot write `uid_map`,
`bwrap --unshare-all` cannot bring loopback up, and `bwrap` without any network
unshare cannot set up a uid map either. No arrangement of these tools works under
that policy: this is a host requirement, not something a sandbox design can route
around. An operator either sets that sysctl to 0 or loads an AppArmor profile
permitting it.

The validator's preflight now builds the entire arrangement before a round
depends on it, rather than checking that `unshare` alone works, and names both of
those settings when it refuses. The earlier check passed on hosts where every
submission would then have failed: a validator-side fault, so charged to no
miner, but abstaining every round.

**One property is stronger.** The sandbox root is assembled from `/usr` and
nothing else, so the validator's home directory, `state/`, its wallet and the
held-out corpus are not merely unreadable inside a submission: they do not
exist there. Under a container that followed from the image being a separate
filesystem; it now follows from never binding the host, and
`tests/unit/test_sandbox_contract.py` fails if a bind is ever added that
re-admits it. A submission that could read the certified references would score
perfectly with every gate passing, which makes this the sharpest edge in the
system.

**One property is weaker, and it is the reason to read this entry.** An image
digest pinned the entire userland: libc, ffmpeg, the CUDA runtime, the
interpreter build. `RUNTIME_PROFILES` now pins the SHA-256 of
`runtime/<profile>/requirements.lock`, a full transitive Python pin plus the
interpreter's minor version. Two validators on the same lock and different
distributions are running the same libraries on different foundations. Nothing in
a namespace-based sandbox can replace that, so it is not claimed:
`runtime/README.md`, `docs/operations/runtime-environment.md` and the module
docstrings all state the boundary.

Two things stand in its place. The check runs against **what is installed**, not
what was downloaded: `provision_runtime.py --check` asks the provisioned
interpreter what it has, so an environment edited after provisioning fails, which
a pulled digest could never detect because there was nothing to drift. And the
environment digest is recorded in every round record, so two validators that
scored a submission differently can be shown to have disagreed about their
environments, later, from the published record alone.

**A latent determinism bug came out with it.** `run_model.seed_everything` set
`os.environ["PYTHONHASHSEED"]`, which does nothing: the interpreter reads that
variable only at startup. So string hashing was randomised in every submission
ever run, and randomised hashing reorders set and dict iteration: enough to fail
the determinism fixture on a model that is perfectly deterministic, and that
rejection landed on the miner. The sandbox now sets it from the declared seed
before the interpreter starts, and `seed_everything` raises a runtime fault
instead of pretending, so the same failure abstains rather than being charged to
a submission.

What operators do differently:

- `apt install bubblewrap`, and a kernel that permits unprivileged user
  namespaces. The validator checks both at startup and refuses to run rather
  than executing a submission unisolated.
- `make runtime` (`scripts/provision_runtime.py`) once per upgrade: about 6 GB.
  Provisioning is deliberately an operator step: a round that stopped to install
  five gigabytes would cost every miner in it.
- `scripts/check_runtime_digests.py` is gone; `provision_runtime.py --check`
  replaces it, and names what differs rather than only failing.

Also in this release: `docs/design.md` and `docs/architecture.md` still described
the pose component, the reference-keypoint extraction step and the 2B parameter
ceiling, all of which specs 4 and 5 had removed from the code. The design
document's avatar product line was justified by pose sequences collected from
miners, which stopped being collected in spec 4; the corpus the subnet already
owns is the actual asset, and keypoints are a function of video the owner can
extract without asking a miner for anything. Two more docs tests now fail if any
of that comes back.

## Spec 5: no parameter cap; a VRAM budget instead

**Breaking for validators.** Minimum GPU goes from 24 GB to **80 GB**. A
validator that provisions less will reject submissions other validators accept,
and the subnet will disagree with itself about the same model.

`R04` is gone. The 2,000,000,000-parameter ceiling made sense when miners chose
their own architectures; it does not now that every miner starts from the same
published base model and competes on training. The cap was forbidding the base
rather than separating good submissions from bad: a LoRA over a 7B base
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

## Spec 4: video in, English out, nothing else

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
  component spent cap on it: for a seventh of the score.
- **It made every round slow.** The validator extracted reference keypoints for
  all 300 clips before anything could be scored, which was the longest stage of a
  round by a wide margin.

What changed:

- `S_total = 0.70 x S_translation + 0.30 x S_generalization`. The 0.15 went to
  the two terms that measure translation.
- The contract is `translate(video_path) -> str` (a dict carrying `translation`
  is still accepted). Nothing else is read back.
- `R11` is retired; the pose layout and frame-count gates are gone, as is
  `scoring/pose_metric.py` and the validator's reference-keypoint extraction.
- `signet.pose` remains, and the runtime still ships the MediaPipe bundle: for
  models that use keypoints **internally**, which is their business and is not
  scored. Uni-Sign-style architectures are unaffected and remain competitive.

A test now fails if any document reintroduces a pose component.

## Spec 3: submissions are models, not containers

**Breaking.** Manifest schema 3.0. A spec-2 manifest does not parse.

The change: miners no longer build or publish a container image. A submission is
a model repository: weights, a `signet_model.py` defining one `Model` class, and
a manifest pinning both by SHA-256. The validator supplies the runtime, mounts
the model read-only, and drives the class with its own runner
(`signet/validator/run_model.py`), which the miner never sees and cannot
influence.

Why: under spec 2 every submission executed code the miner controlled from top
to bottom, and the honest parts of the mechanism (the parameter cap, the
offline guarantee, the determinism fixture) were all enforced against a program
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
miner needs to resubmit, so `__spec_version__` is not bumped: but a validator
running the old code will compute different weights for a round containing
duplicates.

**Reproducibility work landed alongside spec 3**, and applies to every round
scored from here on:

- Every round record carries a `scoring_environment` fingerprint: library
  versions, Unicode tables, BLEURT device, and a SHA-256 over the scoring
  sources themselves, which catches edited metric code that still reports stock
  versions.
- All metric values are rounded to `METRIC_DECIMALS` = 6 before being recorded
  or combined.
- `constraints.txt` pins the versions that decide numbers.
- CI runs the suite, the lint, a docs-versus-constants check, and builds the
  network runtime, with actions pinned by commit SHA.
- **The runtime is published by CI, not by hand.** `RUNTIME_PROFILES` had
  shipped holding `sha256:` and sixty-four zeros, a placeholder that reads as a
  real pin. Every rehearsal pointed at a local image through
  `SandboxConfig.image_overrides`, so nothing exercised the constant, and on
  mainnet it would have failed to pull for every submission in every round.
  Three things now stand behind it: the profile is pinned to a real published
  digest; `tests/unit/test_runtime_profiles.py` rejects a placeholder, a tag
  instead of a digest, and a profile name that misdescribes what the image
  installs; and the `runtime-digest` CI job asks the registry, with no
  credentials, whether the image is actually pullable, because a private
  package fails exactly like a missing one, silently, from the validator's side.
  Publishing goes through the `Publish runtime` workflow, which builds from a
  reviewed commit and prints the digest to pin.
- **Every round publishes an audit bundle** (`signet/audit/`). Content-addressed,
  verified by the validator before publishing, and checkable by anyone with
  `scripts/verify_audit_bundle.py`: no corpus, no credentials, no trust in the
  validator. It re-derives each composite from its components, each emission
  weight from the scores and each rejection from a failed gate, which is the one
  check nothing else in the subnet performs. The references are committed as a
  domain-separated Merkle root fixed at draw time, before any submission runs,
  so they cannot be chosen after the outputs are seen; a disclosed reference is
  proved by inclusion, with the clip id bound into the leaf so it cannot be
  moved to another clip.
- `docs/scoring.md` states what is exactly reproducible and what is only bounded,
  rather than claiming byte-identical scores the neural metric cannot deliver.

## Spec 2: the mechanism gaps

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

## Spec 1: initial mechanism

Frozen artifacts, offline execution on private held-out footage, on-chain
manifest commitments, the composite score, the grounding gate, and the
qualifying/arena emission split.
