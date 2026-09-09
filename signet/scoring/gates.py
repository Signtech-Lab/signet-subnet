"""Hard gates.

A gate is not a score. Each is a yes-or-no condition a submission must satisfy,
and failing any one zeroes it outright regardless of how well it did elsewhere.
Every failure carries a published rejection code (Appendix B of docs/design.md)
so a miner learns exactly what to fix.

They are ordered by cost, because evaluating them in the right order is what
keeps a round affordable. Identity and integrity are decidable from the
commitment and the manifest alone; structural gates need the loaded model;
interface gates need the sandbox's output; and the behavioural gate — grounding
— needs a full scored round. There is no reason to pull twelve gigabytes of
weights for a submission whose manifest declares three billion parameters.

One distinction matters for fairness. Some failures indict the *validator's
host*, not the submission: a sandbox that could not start because the host ran
out of disk has not been shown to fail anything. Those are separated out so an
operator's bad night does not cost a miner a round.
"""

from __future__ import annotations

from signet.common import constants as C
from signet.common.schemas import GateVerdict, Manifest
from signet.scoring.grounding import passes_grounding_gate

#: Failures that indict the execution environment rather than the submission.
#: A round encountering these should retry or abstain, not publish a rejection.
INFRASTRUCTURE_CODES: frozenset[str] = frozenset({"R13"})


def gate(name: str, passed: bool, code: str | None = None, detail: str = "") -> GateVerdict:
    return GateVerdict(name=name, passed=passed, code=code if not passed else None, detail=detail)


def first_failure(verdicts: list[GateVerdict]) -> GateVerdict | None:
    """The first failed gate, which is the one whose code gets published."""
    return next((v for v in verdicts if not v.passed), None)


def is_infrastructure_failure(verdict: GateVerdict | None) -> bool:
    return verdict is not None and verdict.code in INFRASTRUCTURE_CODES


# ---------------------------------------------------------------------------
# Integrity gates — decidable from the manifest and fetched artifacts
# ---------------------------------------------------------------------------


def gate_weight_hashes(ok: bool, problems: list[str]) -> GateVerdict:
    """R01 — every declared weight file matches its recomputed digest."""
    return gate(
        "weight_hashes", ok, "R01",
        "; ".join(problems[:3]) if problems else "",
    )


def gate_weights_reachable(reachable: bool, detail: str = "") -> GateVerdict:
    """R02 — the declared revision exists and is ungated."""
    return gate("weights_reachable", reachable, "R02", detail)


def gate_runtime_available(available: bool, detail: str = "") -> GateVerdict:
    """R03 — the runtime the manifest asks for is one this validator can run.

    Decided from the manifest at admission: a profile this network does not
    offer is the submission's error. Failing to *pull* an offered runtime is
    the validator's own environment and is published as R13 instead.
    """
    return gate("runtime_available", available, "R03", detail)


def gate_model_loaded(loaded: bool, detail: str = "") -> GateVerdict:
    """R03 — the declared entry point loaded in that runtime.

    A submission that cannot be instantiated has not been shown to fail
    anything else, so this is the gate that reports it, and it is the miner's:
    the runtime is published, and building against it is their job.
    """
    return gate("model_loaded", loaded, "R03", detail)


# ---------------------------------------------------------------------------
# Structural gates — need the loaded model
# ---------------------------------------------------------------------------



def gate_parameter_declaration(counted: int, declared: int) -> GateVerdict:
    """R05 — the counted total agrees with what the manifest declared.

    A tolerance is allowed because a miner is not expected to traverse
    identically to the validator. What this catches is a submission declaring a
    small adapter while loading a large frozen base — a misdeclaration, not a
    rounding difference.
    """
    if declared <= 0:
        return gate("parameter_declaration", False, "R05", "declared count non-positive")
    drift = abs(counted - declared) / declared
    return gate(
        "parameter_declaration",
        drift <= C.PARAMETER_DECLARATION_TOLERANCE,
        "R05",
        f"counted {counted:,} vs declared {declared:,} ({drift:.1%} drift)",
    )


def gate_determinism(identical: bool, detail: str = "") -> GateVerdict:
    """R06 — two executions at the declared seed produce byte-identical output.

    Run over a small fixture before the real held-out set, so a non-deterministic
    submission is rejected in seconds rather than after a full round of compute.
    """
    return gate("determinism", identical, "R06", detail)


def gate_no_egress(attempted: bool, detail: str = "") -> GateVerdict:
    """R07 — no network egress attempted during execution.

    The sandbox has no network interface at all, so this gate reports what the
    sandbox observed rather than granting permission. A submission that tries is
    rejected even though the attempt could not have succeeded: it means the code
    path exists, and the artifact is therefore not self-contained.
    """
    return gate("no_egress", not attempted, "R07", detail)


def gate_wallclock(compute_seconds: float, video_seconds: float) -> GateVerdict:
    """R08 — compute stayed inside the budget per second of video.

    The model-load allowance is subtracted first. Loading weights is not
    per-second work, and the executor's kill deadline already grants the same
    allowance — charging it here would reject a submission for a limit it was
    never promised.
    """
    if video_seconds <= 0:
        return gate("wallclock", False, "R08", "no video duration to measure against")
    billed = max(0.0, compute_seconds - C.MODEL_LOAD_ALLOWANCE_SECONDS)
    ratio = billed / video_seconds
    return gate(
        "wallclock",
        ratio <= C.WALLCLOCK_BUDGET_RATIO,
        "R08",
        f"{ratio:.2f}s compute per second of video (budget {C.WALLCLOCK_BUDGET_RATIO}), "
        f"after a {C.MODEL_LOAD_ALLOWANCE_SECONDS:.0f}s load allowance",
    )

def gate_output_wellformed(ok: bool, detail: str = "") -> GateVerdict:
    """R09 — output parses as JSONL, one object per line."""
    return gate("output_wellformed", ok, "R09", detail)


def gate_fields_present(ok: bool, detail: str = "") -> GateVerdict:
    """R10 — every line carries `clip_id` and `translation`. Pose is optional."""
    return gate("fields_present", ok, "R10", detail)


def gate_clip_coverage(n_in: int, n_out: int) -> GateVerdict:
    """R12 — exactly one output line per input clip.

    Both directions matter. Missing lines mean the submission skipped clips it
    found hard, which would otherwise raise its average. Extra or duplicate lines
    mean the output cannot be aligned to references at all.
    """
    return gate(
        "clip_coverage",
        n_in == n_out,
        "R12",
        f"{n_out} output lines for {n_in} input clips",
    )


def gate_unique_submission(unique: bool, detail: str = "") -> GateVerdict:
    """R15 — this model is not an earlier submission resubmitted.

    Judged on behaviour: byte-identical translations across the round's clips.
    The earlier commitment keeps its rank, so copying a published model earns
    nothing and being copied costs the original nothing.
    """
    return gate("unique_submission", unique, "R15", detail)


def gate_sandbox_ran(ok: bool, detail: str = "") -> GateVerdict:
    """R13 — the sandbox started and the submission exited cleanly.

    Classified as infrastructure: a crash may be the submission's fault or the
    host's, and the two are not distinguishable from outside. Rounds retry before
    publishing this as a rejection.
    """
    return gate("sandbox_ran", ok, "R13", detail)


# ---------------------------------------------------------------------------
# Behavioural gate — needs a scored round
# ---------------------------------------------------------------------------


def gate_grounding(canary_ratio: float) -> GateVerdict:
    """R14 — the canary grounding ratio clears the floor.

    The last gate evaluated and the only one that requires having scored the
    submission. It is what stands between the subnet and paying emissions to a
    model that produces fluent in-register English without reading the video.
    """
    return gate(
        "grounding",
        passes_grounding_gate(canary_ratio),
        "R14",
        f"canary grounding ratio {canary_ratio:.2f} "
        f"(floor {C.MIN_CANARY_GROUNDING_RATIO})",
    )


# ---------------------------------------------------------------------------
# Composite evaluation
# ---------------------------------------------------------------------------


def admission_gates(manifest: Manifest) -> list[GateVerdict]:
    """Gates decidable before anything large is downloaded.

    The manifest parser already rejects a declared count over the cap, so by the
    time a manifest exists this is thin. It stays as a named stage because that
    ordering is the thing keeping a round affordable, and a future gate that can
    be decided from the manifest belongs here rather than after the pull.
    """
    return [
        gate(
            "runtime_offered",
            manifest.model.runtime in C.RUNTIME_PROFILES,
            "R03",
            f"runtime {manifest.model.runtime!r}",
        ),
    ]
