"""Networkless model execution.

This module is where the subnet's central architectural commitment is actually
enforced: miners submit frozen models, and the validator runs them itself,
offline, in an environment it built, on data the miner has never seen.

The environment is the validator's, chosen from ``constants.RUNTIME_PROFILES`` by
the profile the manifest names; the submission contributes weights and a loader
class, bound read-only at ``/model``. The runner driving them (``run_model.py``)
is bound from this package, so every submission in every round is executed by
identical code.

Everything else follows from that. Networking is disabled outright, which is
what makes proxying to a frontier vision API impossible rather than merely
discouraged. The clip directory is read-only, so a submission cannot rewrite its
own inputs between the determinism fixture and the real run. Weights come from a
path the validator populated after hash verification, so nothing fetches its own
weights. Resource limits are explicit, because a submission that exhausts the
host is a denial of service against every other submission in the round.

**How the sandbox is built.** Through spec 5 this was a container: one
``docker run`` whose flags carried the guarantees. Spec 6 drops the container
runtime and assembles the same guarantees from the kernel directly: a user and
mount namespace for a size-capped scratch, then ``bwrap`` for the filesystem and
network isolation, then rlimits for memory. Flag for flag:

===========================  ==================================================
was                          is now
===========================  ==================================================
``--network none``           ``bwrap --unshare-all``: no interface to route on
``--read-only`` + mounts     a minimal root; the host's directories are absent
``--cap-drop ALL``           bubblewrap's default: no capabilities at exec
``--security-opt no-new-...``  bubblewrap always sets ``PR_SET_NO_NEW_PRIVS``
``--gpus all``               ``--dev-bind`` of the NVIDIA nodes, no injection
``--memory``                 ``RLIMIT_DATA`` (CUDA's device mappings survive it)
``--cpus``                   ``taskset`` affinity over a fixed CPU list
``--tmpfs /tmp:size=``       a tmpfs sized inside the user namespace
``--user <uid:gid>``         the namespace's mapped root, which *is* that uid
===========================  ==================================================

One property is stronger than it was and worth naming: the sandbox root is built
from ``/usr`` and nothing else, so the validator's own disk (the held-out clips,
the certified references, its wallet) is not merely unreadable but **absent**. A
submission that could read the references would score perfectly and there would
be no mechanism left. Under a container that followed from the image being a
different filesystem; here it follows from never binding the host.

One property is weaker, stated here rather than left to be discovered: an image
digest pinned the whole userland, and a dependency lock does not pin libc,
ffmpeg or the driver. See ``runtime/README.md`` and ``validator.runtime_env``.

The one thing this module does not do is judge. It reports what happened (exit
status, wall-clock, whether egress was attempted) and ``scoring.gates`` decides
what that means.
"""

from __future__ import annotations

import glob
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from signet.common import constants as C
from signet.validator import runtime_env
from signet.validator.run_model import RUNTIME_FAULT


class SandboxUnavailable(RuntimeError):
    """The host cannot build the sandbox at all.

    Distinct from a submission failing: this indicts the validator's own
    environment, and a round hitting it should abstain rather than publish
    rejections for submissions it never actually ran.
    """


@dataclass
class ExecutionResult:
    """What one sandboxed run produced."""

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


# ---------------------------------------------------------------------------
# The sandbox's view of the world
#
# Fixed paths, identical on every validator. Two reasons, both load-bearing: a
# traceback a submission emits is compared between runs and published in the
# audit bundle, so it must not carry the operator's directory layout; and a
# model that hardcodes a path must find the same one everywhere or the round is
# not reproducible.
# ---------------------------------------------------------------------------

RUNTIME_MOUNT = runtime_env.RUNTIME_MOUNT
MODEL_MOUNT = "/model"
CLIPS_MOUNT = "/clips"
OUTPUT_MOUNT = "/out"
RUNNER_MOUNT = "/signet/run_model.py"
#: The subnet package, so a submission can import the keypoint layout and the
#: shared extractor rather than vendoring its own copy. Part of the submission
#: contract (the reference model imports it) and it sits beside the runner so
#: one directory is the whole of what the network puts on the path.
PACKAGE_MOUNT = "/signet"

#: The NVIDIA control nodes. Without these the GPU device files are useless: the
#: driver needs the control node to open a context and the UVM nodes for unified
#: memory, which is how torch allocates.
_NVIDIA_CONTROL = (
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset",
    "/dev/nvidia-caps",
)

#: The sysfs the driver's userspace reads before it will open a device. Measured,
#: not assumed: with no sysfs at all ``cudaGetDeviceCount`` fails with error 304,
#: and bisecting the subtrees showed these two are the whole requirement,
#: ``/sys/devices``, ``/sys/bus``, ``/sys/class`` and ``/sys/kernel`` are not
#: needed. A container mounts all of ``/sys`` read-only; this is what that was
#: actually for, and the rest of the host's hardware state stays out.
_NVIDIA_SYSFS = "/sys/module/nvidia"

#: Read-only host paths the sandbox root is assembled from. ``/usr`` carries the
#: system libraries the driver and ffmpeg live in; the linker cache is how
#: anything finds them. Nothing under /home, /var, /etc/signet or the
#: validator's own tree appears, and that is the point.
_SYSTEM_BINDS = ("/usr",)
#: /etc/fonts is not needed to run anything; matplotlib arrives as a mediapipe
#: dependency and writes "Fontconfig error: Cannot load default config file" to
#: stderr without it. Stderr is quoted in the round record, so this is about not
#: publishing noise that reads like a fault.
#:
#: /sys/devices/system/cpu is not optional in the same sense, it is here because
#: it is a sysfs path, and it is required: MediaPipe links tcmalloc, which reads
#: the CPU list from it and calls abort() when it cannot ("CHECK in NumCPUs").
#: The submission dies with SIGABRT after loading, 40 seconds in, and the failure
#: names tcmalloc rather than a missing mount. A container mounted all of /sys,
#: so this was invisible; found by running the reference model, which is the only
#: way it could have been found.
_SYSTEM_OPTIONAL = (
    "/etc/ld.so.cache",
    "/etc/ld.so.conf.d",
    "/etc/fonts",
    "/sys/devices/system/cpu",
)

#: A synthetic passwd/group, so ``getpwuid`` works for libraries that call it
#: without the host's account names entering the sandbox, or a published
#: record. Fixed content, so it is the same on every validator.
_PASSWD = "signet:x:0:0:signet:/tmp:/bin/sh\n"
_GROUP = "signet:x:0:\n"


@dataclass(frozen=True)
class SandboxConfig:
    """Execution limits and where the runtime lives.

    Operational, not consensus: two validators may run different memory ceilings
    without disagreeing about a score. The wall-clock *budget* is consensus and
    lives in constants; the timeout here is a safety margin above it.
    """

    #: Root holding provisioned runtimes, one directory per profile. ``None``
    #: means ``$SIGNET_RUNTIME_ROOT`` or ``~/.signet/runtimes``.
    runtime_root: Path | None = None
    #: Which GPUs to draw from, ``auto`` takes the first
    #: ``constants.SUBMISSION_GPU_COUNT`` that exist, or name them
    #: (``"2"``, ``"1,3"``) to pin a submission to particular cards. *How many*
    #: is the protocol's and is not configurable here; a validator with spare
    #: cards uses them by scoring several submissions at once, not by giving one
    #: submission more than the network promised it.
    gpu_devices: str = "auto"
    #: Ceiling on host memory, applied as RLIMIT_DATA. Chosen over RLIMIT_AS
    #: because CUDA reserves an enormous virtual address space that RLIMIT_AS
    #: refuses and RLIMIT_DATA does not; measured, not assumed.
    memory_limit_bytes: int = 64 * (1 << 30)
    #: CPUs the sandbox is pinned to, by count.
    cpu_limit: int = 16
    #: Size of the writable scratch mounted at /tmp.
    scratch_bytes: int = 8 * (1 << 30)
    #: Floor on the kill deadline, for fixtures too short for the budget to
    #: cover model load. The deadline itself follows the consensus budget.
    timeout_seconds: int = 3600
    #: Retained on failure so an operator can diagnose a rejected submission.
    keep_failed_output: bool = True
    #: Runtime profile -> provisioned root, overriding the default location.
    #: For a validator that keeps its runtimes elsewhere; operational, not
    #: consensus, and the environment is verified either way.
    runtime_overrides: dict[str, Path] = field(default_factory=dict)

    def runtime_for(self, profile: str) -> Path:
        """The provisioned environment a manifest's runtime profile resolves to."""
        if profile in self.runtime_overrides:
            return Path(self.runtime_overrides[profile])
        if profile not in C.RUNTIME_PROFILES:
            raise SandboxUnavailable(f"unknown runtime profile {profile!r}")
        root = self.runtime_root or runtime_env.default_runtime_root()
        return Path(root) / profile


def _cpu_list(limit: int) -> str | None:
    """The CPUs to pin to, or ``None`` when the host has no more than asked for.

    Returning ``None`` rather than a full list keeps ``taskset`` off the command
    line entirely when it would not constrain anything, so the invocation says
    what it does.
    """
    available = sorted(os.sched_getaffinity(0))
    if limit <= 0 or limit >= len(available):
        return None
    return ",".join(str(cpu) for cpu in available[:limit])


def _gpu_binds(devices: str) -> list[str]:
    """``--dev-bind`` arguments for the GPU nodes.

    No device injection and no container hook: inside a user namespace the
    NVIDIA character devices are the host's, so binding them is the whole of it.

    Exactly ``constants.SUBMISSION_GPU_COUNT`` devices are exposed, never "all".
    The count is half the allocation (a model that loads in the budget on one
    card may not load in the same total spread across two) so a host that chose
    it would be scoring a different thing from the rest of the network. Which
    cards is the operator's to pick; how many is not.
    """
    if devices == "auto":
        candidates = sorted(glob.glob("/dev/nvidia[0-9]*"))
    else:
        candidates = [
            f"/dev/nvidia{index.strip()}" for index in devices.split(",") if index.strip()
        ]
    present = [node for node in candidates if Path(node).exists()]
    if len(present) < C.SUBMISSION_GPU_COUNT:
        raise SandboxUnavailable(
            f"the protocol gives a submission {C.SUBMISSION_GPU_COUNT} GPU(s) and "
            f"gpu_devices={devices!r} resolves to {len(present)}. A validator scores "
            "submissions on GPU; running them on CPU would time out every one of "
            "them and charge the miners for this host's missing hardware"
        )
    if devices != "auto" and len(present) != C.SUBMISSION_GPU_COUNT:
        raise SandboxUnavailable(
            f"gpu_devices={devices!r} names {len(present)} devices, but the protocol "
            f"gives a submission exactly {C.SUBMISSION_GPU_COUNT}. Name that many, or "
            "use 'auto'"
        )
    # Deterministic and bounded: the first N that exist, in device order.
    present = present[:C.SUBMISSION_GPU_COUNT]
    argv: list[str] = []
    for node in present + [n for n in _NVIDIA_CONTROL if Path(n).exists()]:
        argv += ["--dev-bind", node, node]
    # Every loaded nvidia module, whatever this driver release calls them
    # (nvidia, nvidia_uvm, nvidia_modeset, nvidia_drm).
    for sysfs in sorted(glob.glob(f"{_NVIDIA_SYSFS}*")):
        argv += ["--ro-bind", sysfs, sysfs]
    return argv


def _root_binds() -> list[str]:
    """A minimal sandbox root: the system's ``/usr`` and the links into it.

    Explicitly *not* ``--ro-bind / /``. The validator's disk holds the held-out
    clips and the certified references the whole mechanism depends on staying
    secret; a submission that could read them would score perfectly. Here they
    are not unreadable, they are absent.
    """
    argv: list[str] = []
    for path in _SYSTEM_BINDS:
        if not Path(path).is_dir():
            raise SandboxUnavailable(f"the sandbox root needs {path}, which is not a directory")
        argv += ["--ro-bind", path, path]
    # Merged-/usr systems have these as symlinks; older layouts have real
    # directories. Reproduce whichever the host has, so the linker finds the
    # same libraries by the same paths.
    for top in ("/bin", "/lib", "/lib64", "/sbin"):
        if Path(top).is_symlink():
            argv += ["--symlink", os.readlink(top), top]
        elif Path(top).is_dir():
            argv += ["--ro-bind", top, top]
    for path in _SYSTEM_OPTIONAL:
        if Path(path).exists() and not path.startswith("/etc/"):
            argv += ["--ro-bind", path, path]
    return argv


def _interpreter_binds(runtime: Path) -> list[str]:
    """Bind what the runtime's interpreter needs and the system root does not cover.

    A virtual environment is not self-contained: ``bin/python3`` is usually a
    symlink to the interpreter it was built from, and the standard library is
    found through ``pyvenv.cfg``'s ``home`` rather than copied in. When that
    interpreter is the distribution's, ``home`` is under ``/usr`` and the sandbox
    already has it. When it is not (pyenv, conda, a hosted tool cache) nothing
    in the sandbox resolves, and the failure is
    ``execvp .../bin/python3: No such file or directory``, which reads as a
    missing file rather than a missing mount.

    So the base prefix is bound when it falls outside what is already there. It is
    the one host path the sandbox may expose, it holds a Python installation and
    nothing private, and ``_scrub`` keeps it out of anything published.
    """
    config = Path(runtime) / runtime_env.ENV_SUBDIR / "pyvenv.cfg"
    try:
        text = config.read_text(encoding="utf-8")
    except OSError as exc:
        # Binding nothing and letting bwrap run would reproduce the exact
        # failure this function exists to prevent: `execvp .../bin/python3: No
        # such file or directory`, blamed on the submission. The provisioned
        # runtime always has this file.
        raise SandboxUnavailable(
            f"the runtime at {runtime} has no readable {runtime_env.ENV_SUBDIR}/"
            f"pyvenv.cfg ({type(exc).__name__}), so its interpreter cannot be "
            "resolved. Re-provision with scripts/provision_runtime.py"
        ) from exc
    home = ""
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home":
            home = value.strip()
    if not home:
        raise SandboxUnavailable(
            f"the runtime at {runtime} declares no `home` in pyvenv.cfg, so the "
            "interpreter it was built from cannot be found. Re-provision with "
            "scripts/provision_runtime.py"
        )
    # `home` is the directory holding the interpreter; the installation is its
    # parent, which is where the standard library lives.
    base = Path(home).resolve()
    prefix = base.parent if base.name == "bin" else base
    covered = _SYSTEM_BINDS + ("/opt/signet-runtime",)
    if any(str(prefix) == root or str(prefix).startswith(root + "/") for root in covered):
        return []
    if not prefix.is_dir():
        raise SandboxUnavailable(
            f"the runtime's interpreter was built from {prefix}, which does not "
            "exist any more. Re-provision with scripts/provision_runtime.py"
        )
    return ["--ro-bind", str(prefix), str(prefix)]


def _etc_overlays() -> list[str]:
    """Host files bound over the placeholders inside the read-only ``/etc``.

    Separate from ``_root_binds`` only because ordering matters: ``/etc`` has to
    be mounted before anything can be bound inside it.
    """
    argv: list[str] = []
    for path in _SYSTEM_OPTIONAL:
        if path.startswith("/etc/") and Path(path).exists():
            argv += ["--ro-bind", path, path]
    return argv


def _limits(memory_bytes: int, file_bytes: int):
    """Resource limits, applied between fork and exec so everything inherits them."""

    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_DATA, (memory_bytes, memory_bytes))
        # A single file cannot exceed the scratch it would be written into.
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_bytes, file_bytes))
        # No core dumps: a 60 GB model crashing would otherwise write 60 GB.
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


class SandboxExecutor:
    """Runs submissions under the sandbox contract, with no container runtime."""

    def __init__(self, config: SandboxConfig | None = None):
        self.config = config or SandboxConfig()
        for tool in ("bwrap", "unshare"):
            if shutil.which(tool) is None:
                raise SandboxUnavailable(
                    f"{tool!r} is not on PATH; a validator needs it to isolate "
                    "submissions (apt install bubblewrap util-linux)"
                )
        self._preflight()

    def _preflight(self) -> None:
        """Prove the whole arrangement works before a round depends on it.

        Namespaces are a kernel and policy question, not just a binary on PATH:
        an AppArmor profile or ``kernel.unprivileged_userns_clone=0`` refuses
        them, and the failure would otherwise surface mid-round as every
        submission failing for reasons that are not the miners'.
        """
        # The whole arrangement, not just the outer namespaces: nested user
        # namespaces, the mount, the network namespace, and bwrap's own
        # capability requirements inside it. Checking only `unshare` would have
        # passed on a host where bwrap then failed for every submission in every
        # round: which is how this was found, on a runner with
        # apparmor_restrict_unprivileged_userns=1.
        probe = subprocess.run(
            [
                "unshare", "--user", "--map-root-user", "--mount", "--net",
                "bwrap",
                "--unshare-user", "--unshare-ipc", "--unshare-pid",
                "--unshare-uts", "--unshare-cgroup-try",
                # The same root the real sandbox assembles, so the probe fails
                # for the reasons a round would. Without the symlinks the
                # dynamic loader is absent and execvp reports ENOENT, which
                # reads as a missing program rather than a broken root.
                *_root_binds(),
                "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
                "--remount-ro", "/",
                "/usr/bin/env", "true",
            ],
            capture_output=True, text=True,
        )
        if probe.returncode != 0:
            raise SandboxUnavailable(
                "this host cannot build the sandbox "
                f"({probe.stderr.strip() or 'no detail'}). Submissions cannot be "
                "isolated here, so no round can be run honestly. Check that "
                "unprivileged user namespaces are permitted "
                "(kernel.unprivileged_userns_clone, and on Ubuntu 24.04 and later "
                "kernel.apparmor_restrict_unprivileged_userns plus the "
                "bwrap AppArmor profile)"
            )

    def timeout_for(self, video_seconds: float) -> int:
        """Kill deadline for a run over this much video.

        Derived from the consensus budget so a submission cannot be failed for
        exceeding a limit tighter than the one it was promised, with a fixed
        allowance on top for model load, which is not per-second work.
        """
        budget = video_seconds * C.WALLCLOCK_BUDGET_RATIO
        return int(max(self.config.timeout_seconds, budget + C.MODEL_LOAD_ALLOWANCE_SECONDS))

    def ensure_runtime(self, profile: str) -> tuple[bool, str]:
        """Is this host's environment for ``profile`` the one the network pinned?

        Replaces the image pull. There is nothing to fetch (provisioning is an
        operator step, deliberately, because installing five gigabytes mid-round
        is not a thing a validator should discover it needs to do) so this
        verifies instead, against what is installed rather than what was
        downloaded.
        """
        root = self.config.runtime_for(profile)
        if not runtime_env.interpreter(root).is_file():
            return False, (
                f"runtime profile {profile!r} is not provisioned at {root}. Run "
                "scripts/provision_runtime.py before validating"
            )
        try:
            return runtime_env.verify(profile, root)
        except runtime_env.RuntimeEnvError as exc:
            return False, str(exc)

    def _stage(self, scratch: Path) -> tuple[Path, Path, list[str]]:
        """Materialise the sandbox's synthetic ``/etc``, its code directory and
        its scratch mountpoint.

        Returns the scratch mountpoint, the code directory, and the ``/etc``
        binds. The passwd and group files are generated rather than bound from the
        host so no host account name can reach a published record.

        The code directory exists because of a hole a probe from inside the
        sandbox found. Bubblewrap creates the parent of a bind as a writable
        tmpfs directory, and CPython puts the running script's own directory on
        ``sys.path[0]``: so with the runner at ``/signet/run_model.py`` and
        ``/signet`` writable, a submission could write ``/signet/torch.py`` during
        ``load()`` and own the runner's next ``import torch``. The runner counts
        parameters after ``load()``. Making ``/signet`` a read-only *mount* closes
        it, and a mount needs a real directory behind it: this is that directory,
        holding a copy of the package and a placeholder the real runner is bound
        over.
        """
        staging = Path(scratch) / ".sandbox"
        staging.mkdir(parents=True, exist_ok=True)
        mountpoint = staging / "tmp"
        mountpoint.mkdir(exist_ok=True)

        # /etc, staged as a directory so it can be a read-only *mount* rather than
        # a writable tmpfs directory bubblewrap created to hold two binds. Nothing
        # in it grants a submission anything it does not already have: it can run
        # arbitrary code in-process either way: but a writable /etc takes an
        # ld.so.preload, and `--read-only` covered this before spec 6.
        etc = staging / "etc"
        shutil.rmtree(etc, ignore_errors=True)
        etc.mkdir()
        (etc / "passwd").write_text(_PASSWD, encoding="utf-8")
        (etc / "group").write_text(_GROUP, encoding="utf-8")
        # Placeholders for the host paths bound over them. A bind needs its target
        # to exist, and the target is inside a read-only mount by then.
        for path in _SYSTEM_OPTIONAL:
            if not Path(path).exists() or not path.startswith("/etc/"):
                continue
            placeholder = etc / Path(path).name
            if Path(path).is_dir():
                placeholder.mkdir(exist_ok=True)
            else:
                placeholder.touch()

        code = staging / "code"
        package = Path(__file__).resolve().parents[1]
        shutil.rmtree(code, ignore_errors=True)
        code.mkdir()
        # 328 KB of pure Python. Copied rather than symlinked because a symlink's
        # target does not exist inside the sandbox, and copied per run rather than
        # shared so it is always this validator's current code.
        shutil.copytree(
            package, code / package.name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        (code / "run_model.py").touch()

        return mountpoint, code, ["--ro-bind", str(etc), "/etc"]

    def _argv(self, runtime: Path, model_dir: Path, output_dir: Path,
              seed: int, entry: str, extra_mounts: list[tuple[Path, str]]) -> list[str]:
        """The sandbox invocation shared by every mode.

        The model is bound read-only and the runner is the validator's own file,
        so the only thing a submission contributes to this command line is the
        directory its weights sit in.
        """
        runtime = Path(runtime).resolve()
        output_dir = Path(output_dir).resolve()
        runner = Path(__file__).resolve().parent / "run_model.py"
        mountpoint, code, etc_binds = self._stage(output_dir.parent)

        sandbox = [
            "bwrap",
            # Every namespace except the network one, which the launcher below
            # already created. bwrap brings loopback *up* when it unshares the
            # network itself, and that needs CAP_NET_ADMIN in the namespace:
            # which a host with apparmor_restrict_unprivileged_userns=1 does not
            # grant, so `--unshare-all` fails there with
            # "loopback: Failed RTM_NEWADDR: Operation not permitted". Ubuntu
            # 24.04 sets that sysctl by default. `unshare --net` needs no such
            # capability: it leaves loopback down, which is what we want anyway.
            # The isolation is identical: the namespace has no interface to
            # route on either way.
            "--unshare-user",
            "--unshare-ipc",
            "--unshare-pid",
            "--unshare-uts",
            "--unshare-cgroup-try",
            # If the validator dies, so does the submission. Without this a
            # timed-out run could outlive the round that was measuring it.
            "--die-with-parent",
            # Its own session, so it has no controlling terminal to inject into.
            "--new-session",
            # Namespace-scoped capabilities are not privileges over the host, but
            # they are not nothing either: CAP_SYS_ADMIN inside the namespace lets
            # a submission mount over its own paths, and CAP_MKNOD lets it create
            # device nodes on a tmpfs it owns. The container dropped all of them
            # and so does this. Measured before and after: CapEff went from
            # 000001ffffffffff to 0000000000000000.
            "--cap-drop", "ALL",
            # Nothing of the validator's environment crosses in: it holds the
            # store credentials and the wallet path.
            "--clearenv",
            *_root_binds(),
            *_interpreter_binds(runtime),
            *etc_binds,
            *_etc_overlays(),
            "--proc", "/proc",
            "--dev", "/dev",
            *_gpu_binds(self.config.gpu_devices),
            # The size-capped tmpfs mounted by scratchfs, and the only writable
            # scratch the sandbox has.
            "--bind", str(mountpoint), "/tmp",
            "--ro-bind", str(runtime), RUNTIME_MOUNT,
            # A read-only mount, then the validator's own runner bound over the
            # placeholder inside it. Nothing on sys.path is writable.
            "--ro-bind", str(code), PACKAGE_MOUNT,
            "--ro-bind", str(runner), RUNNER_MOUNT,
            "--ro-bind", str(Path(model_dir).resolve()), MODEL_MOUNT,
            "--bind", str(output_dir), OUTPUT_MOUNT,
            "--chdir", "/",
            "--setenv", "HOME", "/tmp",
            "--setenv", "PATH", f"{RUNTIME_MOUNT}/{runtime_env.ENV_SUBDIR}/bin:/usr/bin:/bin",
            "--setenv", "PYTHONPATH", PACKAGE_MOUNT,
            # Determinism, not tidiness. Randomised string hashing reorders
            # every dict and set iteration, which is enough to fail the R06
            # fixture on a model that is otherwise deterministic; the timezone
            # reaches any library that formats a date into its output. Set here
            # because the interpreter reads it only at startup, and derived from
            # the declared seed so the fixture's two runs and the scored run
            # hash identically. ``run_model.seed_everything`` checks it arrived.
            "--setenv", "PYTHONHASHSEED", str(seed),
            "--setenv", "TZ", "UTC",
            "--setenv", "PYTHONUNBUFFERED", "1",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            # The sandbox has no network, so a library that would fetch on first
            # use must be told not to try: reaching for it is an R07 rejection,
            # and it would be one the miner did not write.
            "--setenv", "HF_HUB_OFFLINE", "1",
            "--setenv", "TRANSFORMERS_OFFLINE", "1",
            "--setenv", "HF_HOME", "/tmp/huggingface",
            "--setenv", "XDG_CACHE_HOME", "/tmp/cache",
            "--setenv", "MPLCONFIGDIR", "/tmp/matplotlib",
            # The network's keypoint bundle, offered to any submission that
            # wants it internally and charged to nobody.
            "--setenv", "SIGNET_HOLISTIC_MODEL",
            f"{RUNTIME_MOUNT}/{runtime_env.ASSET_SUBDIR}/holistic_landmarker.task",
            "--setenv", "SIGNET_SEED", str(seed),
            "--setenv", "SIGNET_ENTRY", entry,
            "--setenv", "SIGNET_MODEL", MODEL_MOUNT,
            # The allocation, both halves. The runner refuses to start if the
            # sandbox does not actually expose this many devices, or if any of
            # them is smaller than the budget: a validator that cannot enforce
            # the allocation abstains rather than scoring something nobody else
            # can reproduce.
            "--setenv", "SIGNET_VRAM_GIB", str(C.SUBMISSION_VRAM_GIB),
            "--setenv", "SIGNET_GPU_COUNT", str(C.SUBMISSION_GPU_COUNT),
        ]
        for src, dst in extra_mounts:
            sandbox += ["--ro-bind", str(Path(src).resolve()), dst]
        # Last, once every mountpoint above has been created: the sandbox root is
        # itself an unsized tmpfs, so a submission could write to `/` until the
        # host ran out of memory: the exact denial of service the sized scratch
        # exists to prevent, through a door beside it. Not recursive, so /tmp and
        # /out stay writable.
        sandbox += ["--remount-ro", "/"]
        sandbox += [
            f"{RUNTIME_MOUNT}/{runtime_env.ENV_SUBDIR}/bin/python3",
            RUNNER_MOUNT,
        ]

        # Outer layer: a user, mount and network namespace. The mount namespace is
        # so the scratch can be mounted at a size bubblewrap 0.6 cannot set
        # itself; the network namespace is the R07 guarantee, made here rather
        # than in bwrap because it needs no capability this way. It execs into the
        # sandbox above, so nothing runs between the mount and the isolation.
        launcher = [
            "unshare", "--user", "--map-root-user", "--mount", "--net",
            sys.executable, "-m", "signet.validator.scratchfs",
            str(mountpoint), str(self.config.scratch_bytes), "--",
        ]
        cpus = _cpu_list(self.config.cpu_limit)
        prefix = ["taskset", "-c", cpus] if cpus else []
        return prefix + launcher + sandbox

    def _env(self) -> dict[str, str]:
        """Environment for the *launcher*, not the sandbox.

        The sandbox clears its own environment, so nothing here reaches the
        submission; this only lets ``unshare`` find the launcher module.
        """
        package_root = Path(__file__).resolve().parents[2]
        return {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": str(package_root),
            "PYTHONHASHSEED": "0",
            "LANG": "C.UTF-8",
        }

    def _interpreter_prefix(self, runtime: Path) -> str:
        """The base prefix bound for this runtime, or "" when none was needed."""
        binds = _interpreter_binds(runtime)
        return binds[1] if binds else ""

    def _scrub(self, text: str, paths: dict[str, str]) -> str:
        """Replace host paths with their sandbox equivalents.

        Output from a run is quoted in round records and audit bundles, which are
        public. A traceback from inside the sandbox already uses sandbox paths;
        this catches the launcher's own messages, which do not.
        """
        for host, inside in paths.items():
            if host:
                text = text.replace(host, inside)
        return text

    def _run_sandbox(self, argv: list[str], timeout: int,
                     scrub: dict[str, str]) -> tuple[int, str, str, bool, float]:
        started = time.monotonic()
        try:
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=timeout,
                env=self._env(), preexec_fn=_limits(
                    self.config.memory_limit_bytes, self.config.scratch_bytes
                ),
            )
            exit_code, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
            timed_out = False
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        elapsed = time.monotonic() - started
        return (
            exit_code,
            self._scrub(stdout, scrub),
            self._scrub(stderr, scrub),
            timed_out,
            elapsed,
        )

    def run(
        self,
        runtime: Path,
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

        argv = self._argv(runtime, model_dir, output_dir, seed, entry,
                          [(Path(clips_dir), CLIPS_MOUNT)])
        argv += ["--mode", "translate", "--clips", CLIPS_MOUNT,
                 "--out", f"{OUTPUT_MOUNT}/predictions.jsonl"]

        scrub = {
            str(Path(model_dir).resolve()): MODEL_MOUNT,
            str(Path(clips_dir).resolve()): CLIPS_MOUNT,
            str(output_dir): OUTPUT_MOUNT,
            str(Path(runtime).resolve()): RUNTIME_MOUNT,
            self._interpreter_prefix(runtime): "<python>",
        }
        timeout = self.timeout_for(video_seconds)
        exit_code, stdout, stderr, timed_out, elapsed = self._run_sandbox(argv, timeout, scrub)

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
        runtime: Path,
        model_dir: Path,
        entry: str,
        scratch: Path,
        seed: int,
    ) -> tuple[int | None, str, bool]:
        """Count the submission's parameters by traversal, inside the sandbox.

        The model is loaded exactly as it will be for translation and every
        loaded module is walked. Returns the count, or ``None`` with the reason
        when the run could not complete: which is charged to nobody: it is
        classified with sandbox failures, not as a misdeclaration.
        """
        output_dir = Path(scratch).resolve() / "parameters"
        output_dir.mkdir(parents=True, exist_ok=True)

        argv = self._argv(runtime, model_dir, output_dir, seed, entry, [])
        argv += ["--mode", "count", "--out", f"{OUTPUT_MOUNT}/parameters.json"]
        scrub = {
            str(Path(model_dir).resolve()): MODEL_MOUNT,
            str(output_dir): OUTPUT_MOUNT,
            str(Path(runtime).resolve()): RUNTIME_MOUNT,
            self._interpreter_prefix(runtime): "<python>",
        }
        exit_code, _stdout, stderr, timed_out, _elapsed = self._run_sandbox(
            argv, self.config.timeout_seconds, scrub
        )
        if timed_out:
            return None, f"loading did not finish in {self.config.timeout_seconds}s", False
        if _egress_attempted(stderr):
            # Reaching for the network during load is the same offence as
            # reaching for it during translation, and this run happens first.
            return None, "network egress attempted while loading the model", True
        if RUNTIME_FAULT in stderr:
            # The runner declared the runtime itself unusable. Charging that to
            # the submission would reject every miner in the round for a fault
            # on this host.
            return None, f"runtime fault: {stderr[-500:].strip()}", False
        if exit_code != 0:
            # The runtime is the network's and the entry point is the miner's, so
            # a model that will not instantiate is the submission's failure.
            return None, f"model did not load: {stderr[-500:].strip()}", True
        try:
            record = json.loads((output_dir / "parameters.json").read_text(encoding="utf-8"))
            counted = int(record["total_parameters"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return None, f"count wrote no usable record: {type(exc).__name__}: {exc}", False
        return counted, f"traversed {record.get('torch_parameters', 0):,} torch parameters", False

    def run_determinism_fixture(
        self,
        runtime: Path,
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
            result = self.run(runtime, model_dir, entry, fixture_dir, out, seed, video_seconds)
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


#: Substrings in sandbox stderr that indicate an egress attempt. Networking is
#: already disabled, so these are evidence the code path exists, not evidence it
#: succeeded, which is enough to reject under R07.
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
    """Parse a sandbox's JSONL output into clip_id -> ClipPrediction.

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
