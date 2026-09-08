"""Networkless model execution.

This module is where the subnet's central architectural commitment is actually
enforced: miners submit frozen models, and the validator runs them itself,
offline, in an environment it built, on data the miner has never seen.

The image is the validator's, chosen from ``constants.RUNTIME_PROFILES`` by the
profile the manifest names; the submission contributes weights and a loader
class, mounted read-only at ``/model``. The runner driving them
(``run_model.py``) is mounted from this package, so every submission in every
round is executed by identical code.

Everything else follows from that. Networking is disabled outright, which is
what makes proxying to a frontier vision API impossible rather than merely
discouraged. The clip directory is mounted read-only, so a submission cannot
rewrite its own inputs between the determinism fixture and the real run.
Weights are mounted from a path the validator populated after hash
verification, so nothing fetches its own weights. Resource limits are explicit,
because a submission that exhausts the host is a denial of service against every
other submission in the round.

The one thing this module does not do is judge. It reports what happened —
exit status, wall-clock, whether egress was attempted — and ``scoring.gates``
decides what that means.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from signet.common import constants as C
from signet.validator.run_model import RUNTIME_FAULT


class SandboxUnavailable(RuntimeError):
    """The host cannot run containers at all.

    Distinct from a submission failing: this indicts the validator's own
    environment, and a round hitting it should abstain rather than publish
    rejections for submissions it never actually ran.
    """


@dataclass
class ExecutionResult:
    """What one container run produced."""

    exit_code: int
    wall_clock_seconds: float
    stdout: str
    stderr: str
    output_path: Path | None
    egress_attempted: bool = False
    timed_out: bool = False
    diagnostics: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.output_path is not None


@dataclass(frozen=True)
class SandboxConfig:
    """Execution limits.

    Operational, not consensus: two validators may run different memory ceilings
    without disagreeing about a score. The wall-clock *budget* is consensus and
    lives in constants; the timeout here is a safety margin above it.
    """

    runtime: str = "docker"
    #: GPUs exposed to the container. `all` mirrors reference hardware.
    gpus: str = "all"
    memory_limit: str = "64g"
    #: Cap on writable scratch inside the container.
    tmpfs_size: str = "8g"
    cpu_limit: str = "16"
    #: Floor on the kill deadline, for fixtures too short for the budget to
    #: cover model load. The deadline itself follows the consensus budget.
    timeout_seconds: int = 3600
    #: Retained on failure so an operator can diagnose a rejected submission.
    keep_failed_output: bool = True
    #: Runtime profile -> image, overriding ``constants.RUNTIME_PROFILES``.
    #: For a validator running a locally built runtime; operational, not
    #: consensus, and a validator using it is answerable for the difference.
    image_overrides: dict[str, str] = field(default_factory=dict)

    def image_for(self, profile: str) -> str:
        """The image a manifest's runtime profile resolves to."""
        if profile in self.image_overrides:
            return self.image_overrides[profile]
        try:
            return C.RUNTIME_PROFILES[profile]
        except KeyError:
            raise SandboxUnavailable(f"unknown runtime profile {profile!r}") from None



def _host_user() -> str:
    """``uid:gid`` of the validator process, for ``docker run --user``."""
    return f"{os.getuid()}:{os.getgid()}"

class ContainerExecutor:
    """Runs submission images under the sandbox contract."""

    def __init__(self, config: SandboxConfig | None = None):
        self.config = config or SandboxConfig()
        if shutil.which(self.config.runtime) is None:
            raise SandboxUnavailable(
                f"{self.config.runtime!r} not found on PATH; a validator must be "
                "able to run containers"
            )

    def timeout_for(self, video_seconds: float) -> int:
        """Kill deadline for a run over this much video.

        Derived from the consensus budget so a submission cannot be failed for
        exceeding a limit tighter than the one it was promised, with a fixed
        allowance on top for model load, which is not per-second work.
        """
        budget = video_seconds * C.WALLCLOCK_BUDGET_RATIO
        return int(max(self.config.timeout_seconds, budget + 900))

    def pull(self, image: str) -> bool:
        """Pull the runtime image by digest. Returns False if unreachable.

        This is the validator's own image, named by the manifest's runtime
        profile and pinned in ``constants.RUNTIME_PROFILES``. A submission
        cannot influence which image runs, only which of the offered profiles
        it asks for.
        """
        proc = subprocess.run(
            [self.config.runtime, "pull", image],
            capture_output=True, text=True, timeout=1800,
        )
        return proc.returncode == 0

    def _argv(self, image: str, model_dir: Path, output_dir: Path,
              seed: int, entry: str, extra_mounts: list[tuple[Path, str]]) -> list[str]:
        """The sandbox invocation shared by every mode.

        The model is mounted read-only and the runner is the validator's own
        file, so the only thing a submission contributes to this command line is
        the directory its weights sit in.
        """
        runner = Path(__file__).resolve().parent / "run_model.py"
        argv = [
            self.config.runtime, "run", "--rm",
            # The gate that makes proxying impossible. Not a firewall rule the
            # container could route around: there is no interface to route on.
            "--network", "none",
            "--gpus", self.config.gpus,
            "--memory", self.config.memory_limit,
            "--cpus", self.config.cpu_limit,
            # No privilege escalation, no new capabilities, read-only rootfs
            # with an explicit writable scratch.
            "--read-only",
            "--security-opt", "no-new-privileges",
            "--cap-drop", "ALL",
            "--tmpfs", f"/tmp:rw,size={self.config.tmpfs_size},exec",
            # The container runs as the validator's own user, not root: with
            # every capability dropped, root could not even write the output
            # mount the validator owns, and no submission needs to be root.
            "--user", _host_user(),
            "--env", "HOME=/tmp",
            "--mount", f"type=bind,src={Path(model_dir).resolve()},dst=/model,readonly",
            "--mount", f"type=bind,src={runner},dst=/signet/run_model.py,readonly",
            "--mount", f"type=bind,src={Path(output_dir).resolve()},dst=/out",
            "--env", f"SIGNET_SEED={seed}",
            "--env", f"SIGNET_ENTRY={entry}",
            "--env", "SIGNET_MODEL=/model",
            # Same ceiling on every validator, whatever card is underneath.
            "--env", f"SIGNET_VRAM_GIB={C.SUBMISSION_VRAM_GIB}",
        ]
        for src, dst in extra_mounts:
            argv += ["--mount", f"type=bind,src={Path(src).resolve()},dst={dst},readonly"]
        argv += ["--entrypoint", "python3", image, "/signet/run_model.py"]
        return argv

    def run(
        self,
        image: str,
        model_dir: Path,
        entry: str,
        clips_dir: Path,
        output_dir: Path,
        seed: int,
        video_seconds: float,
    ) -> ExecutionResult:
        """Execute one submission over a clip directory."""
        output_dir = Path(output_dir).resolve()
        # A retry must not inherit the first attempt's file: a run that dies
        # before writing would otherwise be scored on stale predictions.
        shutil.rmtree(output_dir, ignore_errors=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        argv = self._argv(image, model_dir, output_dir, seed, entry,
                          [(Path(clips_dir), "/clips")])
        argv += ["--mode", "translate", "--clips", "/clips",
                 "--out", "/out/predictions.jsonl"]

        timeout = self.timeout_for(video_seconds)
        started = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
            exit_code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        elapsed = time.monotonic() - started

        output_path = output_dir / "predictions.jsonl"
        result = ExecutionResult(
            exit_code=exit_code,
            wall_clock_seconds=elapsed,
            stdout=stdout[-8000:],
            stderr=stderr[-8000:],
            output_path=output_path if output_path.is_file() else None,
            timed_out=timed_out,
            egress_attempted=_egress_attempted(stderr),
        )
        if timed_out:
            result.diagnostics.append(f"killed after {timeout}s")
        if exit_code != 0:
            result.diagnostics.append(f"exit {exit_code}: {stderr[-500:].strip()}")
        if result.output_path is None:
            result.diagnostics.append("no predictions.jsonl was written")
        return result

    def run_parameter_count(
        self,
        image: str,
        model_dir: Path,
        entry: str,
        scratch: Path,
        seed: int,
    ) -> tuple[int | None, str, bool]:
        """Count the submission's parameters by traversal, inside the sandbox.

        The model is loaded exactly as it will be for translation and every
        loaded module is walked. Returns the count, or ``None`` with the reason
        when the run could not complete — which is charged to nobody: it is
        classified with container failures, not as a misdeclaration.
        """
        output_dir = Path(scratch).resolve() / "parameters"
        output_dir.mkdir(parents=True, exist_ok=True)

        argv = self._argv(image, model_dir, output_dir, seed, entry, [])
        argv += ["--mode", "count", "--out", "/out/parameters.json"]
        try:
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=self.config.timeout_seconds
            )
        except subprocess.TimeoutExpired:
            return None, f"loading did not finish in {self.config.timeout_seconds}s", False
        if _egress_attempted(proc.stderr):
            # Reaching for the network during load is the same offence as
            # reaching for it during translation, and this run happens first.
            return None, "network egress attempted while loading the model", True
        if RUNTIME_FAULT in proc.stderr:
            # The runner declared the runtime itself unusable. Charging that to
            # the submission would reject every miner in the round for a fault
            # on this host.
            return None, f"runtime fault: {proc.stderr[-500:].strip()}", False
        if proc.returncode != 0:
            # The runtime is published and the entry point is the miner's, so a
            # model that will not instantiate is the submission's failure.
            return None, f"model did not load: {proc.stderr[-500:].strip()}", True
        try:
            record = json.loads((output_dir / "parameters.json").read_text(encoding="utf-8"))
            counted = int(record["total_parameters"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return None, f"count wrote no usable record: {type(exc).__name__}: {exc}", False
        return counted, f"traversed {record.get('torch_parameters', 0):,} torch parameters", False

    def run_determinism_fixture(
        self,
        image: str,
        model_dir: Path,
        entry: str,
        fixture_dir: Path,
        scratch: Path,
        seed: int,
        video_seconds: float,
    ) -> tuple[bool, str]:
        """Run the same fixture twice and compare output bytes.

        Run before the real held-out set so a non-deterministic submission costs
        seconds of fixture compute rather than a full round.
        """
        digests: list[str] = []
        for attempt in range(2):
            out = Path(scratch) / f"determinism_{attempt}"
            result = self.run(image, model_dir, entry, fixture_dir, out, seed, video_seconds)
            if not result.ok:
                return False, f"fixture run {attempt} did not complete: exit {result.exit_code}"
            digests.append(_stable_digest(result.output_path))

        if digests[0] != digests[1]:
            return False, "two runs at the declared seed produced different output"
        return True, "byte-identical across two runs"


def _stable_digest(path: Path) -> str:
    """Digest of a prediction file, insensitive to line order.

    Order-insensitive because the contract fixes the set of lines, not their
    sequence, and a submission that iterates a directory in filesystem order is
    not non-deterministic in any sense the gate means to catch.
    """
    import hashlib

    lines = sorted(path.read_text(encoding="utf-8").splitlines())
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


#: Substrings in container stderr that indicate an egress attempt. Networking is
#: already disabled, so these are evidence the code path exists, not evidence it
#: succeeded — which is enough to reject under R07.
_EGRESS_MARKERS = (
    "Temporary failure in name resolution",
    "Network is unreachable",
    "Failed to establish a new connection",
    "NewConnectionError",
    "getaddrinfo failed",
    "Could not resolve host",
)


def _egress_attempted(stderr: str) -> bool:
    return any(marker in stderr for marker in _EGRESS_MARKERS)


def parse_predictions(path: Path, expected_clip_ids: list[str]):
    """Parse a container's JSONL output into clip_id -> ClipPrediction.

    Returns ``(predictions, verdicts)``. Parsing never raises on malformed
    submission output: a bad line is a rejection with a published code, not an
    exception that halts the round.
    """
    from signet.common.schemas import ClipPrediction, SchemaError
    from signet.scoring import gates

    predictions: dict[str, ClipPrediction] = {}
    verdicts = []

    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        verdicts.append(gates.gate_output_wellformed(False, f"unreadable output: {exc}"))
        return predictions, verdicts

    malformed: list[str] = []
    missing_fields: list[str] = []

    for lineno, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            pred = ClipPrediction.parse_line(line)
        except SchemaError as exc:
            (missing_fields if exc.code == "R10" else malformed).append(
                f"line {lineno}: {exc.detail}"
            )
            continue
        predictions[pred.clip_id] = pred

    verdicts.append(gates.gate_output_wellformed(not malformed, "; ".join(malformed[:3])))
    verdicts.append(gates.gate_fields_present(not missing_fields, "; ".join(missing_fields[:3])))
    # Only lines for clips that were asked for count; an unknown clip_id cannot
    # stand in for a missing one.
    expected = set(expected_clip_ids)
    unknown = sorted(set(predictions) - expected)
    for clip_id in unknown:
        predictions.pop(clip_id)
    verdicts.append(gates.gate_clip_coverage(len(expected), len(predictions)))
    if unknown:
        verdicts[-1] = gates.gate(
            "clip_coverage", verdicts[-1].passed and not unknown, "R12",
            f"{verdicts[-1].detail}; unknown clip ids: {', '.join(unknown[:3])}",
        )
    return predictions, verdicts
