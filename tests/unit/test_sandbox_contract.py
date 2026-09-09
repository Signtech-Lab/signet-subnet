"""The sandbox must not be able to see the held-out corpus.

This file inherits a threat from the one it replaces. Under Docker the danger was
the *build context*: the runtime image was built with the repository root as its
context, `state/` sits in that root holding the private clips and
`translations.tsv` (the certified references) and anything in the context could
be COPYed into a layer of a publicly pulled image. A `.dockerignore` allowlist
stood between the corpus and the registry.

Spec 6 removed the container, and with it that surface. The danger did not go
away, it moved: the sandbox is now assembled from host bind mounts, and one
`--ro-bind / /` would hand a submission the corpus directly. That is worse than
the old leak: not a published artefact someone has to notice, but a model that
reads the references and scores perfectly while every gate passes.

So these tests are the same tests in a new place: the mount set is an allowlist,
nothing re-admits the host, and the isolation flags that carry the published
guarantees are actually on the command line.

Structural and offline. They construct the argv rather than running it, so they
check the contract on any machine: no GPU, no kernel namespaces, no root. The
live counterpart that actually executes a submission is in
`tests/integration/`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from signet.common import constants as C
from signet.validator import executor as ex

ROOT = Path(__file__).resolve().parents[2]

#: Stands in for the GPU binds so these tests run where there is no GPU. What
#: they are about is what the *rest* of the command line does; `_gpu_binds` has
#: its own tests below.
_FAKE_GPU = ["--dev-bind", "/dev/nvidia0", "/dev/nvidia0"]


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """An executor whose argv can be inspected without a GPU or a kernel that
    allows namespaces."""
    monkeypatch.setattr(ex, "_gpu_binds", lambda devices: list(_FAKE_GPU))
    monkeypatch.setattr(ex.SandboxExecutor, "_preflight", lambda self: None)
    monkeypatch.setattr(ex.shutil, "which", lambda name: f"/usr/bin/{name}")
    # A provisioned runtime always carries this, and `_interpreter_binds` refuses
    # to run without it. `home = /usr/bin` is the ordinary case: the interpreter
    # is the distribution's, already inside the sandbox root, so it adds no bind
    # and the mount-set assertions below stay about everything else.
    env = tmp_path / "runtime" / ex.runtime_env.ENV_SUBDIR
    env.mkdir(parents=True, exist_ok=True)
    (env / "pyvenv.cfg").write_text("home = /usr/bin\nversion = 3.12.0\n", encoding="utf-8")
    return ex.SandboxExecutor(ex.SandboxConfig(runtime_overrides={
        C.DEFAULT_RUNTIME: tmp_path / "runtime",
    }))


@pytest.fixture
def argv(sandbox, tmp_path):
    model = tmp_path / "model"
    clips = tmp_path / "clips"
    out = tmp_path / "scratch" / "out"
    for path in (model, clips, out):
        path.mkdir(parents=True, exist_ok=True)
    return sandbox._argv(
        tmp_path / "runtime", model, out, seed=42,
        entry="signet_model:Model", extra_mounts=[(clips, ex.CLIPS_MOUNT)],
    )


def _binds(argv: list[str]) -> list[tuple[str, str, str]]:
    """Every bind on the command line, as (kind, source, destination)."""
    kinds = {"--ro-bind", "--bind", "--dev-bind"}
    return [
        (argv[i], argv[i + 1], argv[i + 2])
        for i, token in enumerate(argv)
        if token in kinds
    ]


# ---------------------------------------------------------------------------
# The allowlist
# ---------------------------------------------------------------------------

def test_the_host_root_is_never_bound(argv):
    """The one line that would end the mechanism."""
    for kind, source, destination in _binds(argv):
        assert not (source == "/" or destination == "/"), (
            f"{kind} binds the host root ({source} -> {destination}); a submission "
            "could read the held-out clips and the certified references"
        )


def test_only_public_code_is_bound_out_of_the_repository(argv, tmp_path):
    """`state/` is in the repository and holds the corpus and the references.

    Two things from the tree are deliberately bound, and both are code the world
    can already read: the runner, and the `signet` package a submission imports.
    Anything else from the repository is a leak: `state/` most of all, and this
    is the test that would catch a bind added for convenience.
    """
    allowed = (
        str(tmp_path),
        str(ROOT / "signet" / "validator" / "run_model.py"),
        str(ROOT / "signet"),
    )
    for kind, source, _destination in _binds(argv):
        if source.startswith(allowed):
            continue
        assert not source.startswith(str(ROOT)), (
            f"{kind} binds {source}, which is inside the repository; the corpus "
            "lives there"
        )
        assert not source.startswith(str(Path.home())), (
            f"{kind} binds {source}, which is inside a home directory"
        )


def test_the_held_out_corpus_is_never_bound(argv, tmp_path, monkeypatch, sandbox):
    """The specific path, named, rather than inferred from a prefix rule.

    A submission that reads `state/corpus/translations.tsv` scores perfectly on
    every clip with every gate passing, and nothing else in the system would
    notice. `state/` is also where a bind would most plausibly be added by
    accident, because it is where the clips already are.
    """
    for _kind, source, destination in _binds(argv):
        assert "state/corpus" not in source, f"{source} is the held-out corpus"
        assert "translations" not in source, f"{source} is the reference file"
        assert not destination.startswith("/state"), destination


def test_only_the_output_directory_and_the_scratch_are_writable(argv):
    """Read-only everywhere else, so a submission cannot rewrite its own inputs
    between the determinism fixture and the scored run."""
    writable = [
        (source, destination)
        for kind, source, destination in _binds(argv)
        if kind == "--bind"
    ]
    assert {destination for _source, destination in writable} == {ex.OUTPUT_MOUNT, "/tmp"}, (
        f"unexpected writable mounts: {writable}"
    )


def test_the_model_and_the_clips_are_read_only(argv):
    destinations = {
        destination: kind for kind, _source, destination in _binds(argv)
    }
    assert destinations[ex.MODEL_MOUNT] == "--ro-bind"
    assert destinations[ex.CLIPS_MOUNT] == "--ro-bind"


# ---------------------------------------------------------------------------
# The flags that carry the published guarantees
# ---------------------------------------------------------------------------

def test_networking_is_unshared(argv):
    """R07 is a published rejection code. It has to be true, not intended.

    The network namespace comes from the launcher rather than from bwrap, and the
    distinction is not cosmetic: bwrap brings loopback *up* when it unshares the
    network, which needs CAP_NET_ADMIN in the namespace, and a host with
    `apparmor_restrict_unprivileged_userns=1` (the Ubuntu 24.04 default) refuses
    it. `unshare --net` needs no capability and leaves loopback down, which is
    what we want anyway. Either way the namespace has no interface to route on.
    """
    assert "--net" in argv[:argv.index("bwrap")], (
        "the launcher does not create a network namespace, so the sandbox "
        "inherits the host's network and every claim about offline execution "
        "and R07 is false"
    )
    # bwrap must not unshare the network itself, or it fails on any host that
    # restricts capabilities in an unprivileged user namespace.
    assert "--unshare-all" not in argv
    assert "--unshare-net" not in argv
    for flag in ("--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-uts"):
        assert flag in argv, f"the sandbox does not unshare {flag[len('--unshare-'):]}"


def test_the_validators_environment_does_not_cross_into_the_sandbox(argv):
    """It holds the store credentials and the wallet path."""
    assert "--clearenv" in argv
    # Everything the sandbox does get is set explicitly, after the clear.
    assert argv.index("--clearenv") < argv.index("--setenv")


def test_capabilities_are_dropped(argv):
    """The sandbox runs as the mapped root of a user namespace, so without this
    it holds every capability *within* that namespace, measured as CapEff
    000001ffffffffff. Those are not privileges over the host, but CAP_SYS_ADMIN
    inside the namespace lets a submission mount over its own paths and CAP_MKNOD
    lets it make device nodes. The container dropped them; so does this."""
    index = argv.index("--cap-drop")
    assert argv[index:index + 2] == ["--cap-drop", "ALL"]


def test_the_sandbox_root_is_read_only(argv):
    """`/` is an unsized tmpfs bubblewrap creates. Left writable, a submission
    fills it until the host runs out of memory: the same denial of service the
    size-capped scratch prevents, through the door beside it.

    The remount must come after every bind, because creating a mountpoint writes
    to the root it is being created in.
    """
    index = argv.index("--remount-ro")
    assert argv[index:index + 2] == ["--remount-ro", "/"]
    last_bind = max(
        i for i, token in enumerate(argv)
        if token in {"--ro-bind", "--bind", "--dev-bind", "--symlink", "--tmpfs", "--proc", "--dev"}
    )
    assert argv.index("--remount-ro") > last_bind, (
        "the root is remounted read-only before a mount is created inside it"
    )


def test_etc_is_a_read_only_mount_not_a_writable_directory(argv):
    """Bubblewrap creates the parent of a bind as a writable tmpfs directory. A
    writable /etc takes an ld.so.preload: not an escape, since a submission runs
    its own code anyway, but `--read-only` covered it before spec 6."""
    binds = {destination for _kind, _source, destination in _binds(argv)}
    assert "/etc" in binds, "/etc is a writable directory rather than a read-only mount"


def test_the_runner_is_the_validators_own_file(argv):
    """Every submission in every round is driven by identical code, which is
    what makes the parameter count and the offline guarantee checkable rather
    than declared."""
    runner = [
        source for _kind, source, destination in _binds(argv)
        if destination == ex.RUNNER_MOUNT
    ]
    assert runner == [str(ROOT / "signet" / "validator" / "run_model.py")]
    assert argv[-1] == ex.RUNNER_MOUNT or ex.RUNNER_MOUNT in argv


def test_the_interpreter_comes_from_the_pinned_runtime(argv):
    """Not the host's python: that is the validator's own environment, which is
    a different version and is not what any profile names."""
    interpreter = argv[[i for i, t in enumerate(argv) if t == ex.RUNNER_MOUNT][-1] - 1]
    assert interpreter.startswith(ex.RUNTIME_MOUNT), interpreter


def test_the_vram_budget_and_the_seed_are_passed(argv):
    """Consensus values. A validator that forgot them would score a submission
    against different limits than everyone else."""
    settings = {
        argv[i + 1]: argv[i + 2] for i, token in enumerate(argv) if token == "--setenv"
    }
    assert settings["SIGNET_VRAM_GIB"] == str(C.SUBMISSION_VRAM_GIB)
    assert settings["SIGNET_SEED"] == "42"
    assert settings["SIGNET_MODEL"] == ex.MODEL_MOUNT
    # Set before the interpreter starts, which is the only time it has an
    # effect; run_model refuses to run if it did not arrive.
    assert settings["PYTHONHASHSEED"] == "42"


def test_offline_flags_are_set_for_libraries_that_would_fetch(argv):
    """The sandbox has no network, so a library reaching for one produces an R07
    the miner did not write."""
    settings = {
        argv[i + 1]: argv[i + 2] for i, token in enumerate(argv) if token == "--setenv"
    }
    assert settings["HF_HUB_OFFLINE"] == "1"
    assert settings["TRANSFORMERS_OFFLINE"] == "1"


def test_every_path_inside_the_sandbox_is_fixed(argv):
    """Round records and audit bundles quote a submission's output. If the paths
    inside depended on where an operator provisioned things, a traceback would
    publish the operator's directory layout."""
    for _kind, _source, destination in _binds(argv):
        assert destination.startswith(("/model", "/clips", "/out", "/tmp", "/opt", "/signet",
                                       "/usr", "/bin", "/lib", "/sbin", "/etc", "/dev", "/sys")), (
            f"{destination} is not one of the sandbox's fixed paths"
        )


# ---------------------------------------------------------------------------
# Mounts that only a real submission revealed
#
# Both of these were missing from the first working sandbox, and neither showed
# up in a unit test or a synthetic model. They were found by running the
# reference model (2.3 GB, MediaPipe in the loop) and they are pinned here so
# the next person does not have to find them the same way.
# ---------------------------------------------------------------------------

def test_the_subnet_package_is_importable_inside_the_sandbox(argv):
    """Part of the submission contract: a model imports the keypoint layout and
    the shared extractor instead of vendoring them. The reference model does
    exactly this, and without the bind it fails with `ModuleNotFoundError: No
    module named 'signet'`, which reads like the miner's packaging error."""
    binds = {destination: source for _kind, source, destination in _binds(argv)}
    assert ex.PACKAGE_MOUNT in binds, (
        "the code directory is not bound; a submission cannot import signet"
    )
    staged = Path(binds[ex.PACKAGE_MOUNT])
    assert (staged / "signet" / "__init__.py").is_file(), (
        f"{staged} is bound as the code directory but holds no signet package"
    )
    # The mount is read-only and it is sys.path[0], which is the whole point.
    assert [
        kind for kind, _source, destination in _binds(argv)
        if destination == ex.PACKAGE_MOUNT
    ] == ["--ro-bind"]
    settings = {
        argv[i + 1]: argv[i + 2] for i, token in enumerate(argv) if token == "--setenv"
    }
    assert settings["PYTHONPATH"] == ex.PACKAGE_MOUNT, (
        "the package is bound but not on the path, which is the same thing as absent"
    )


def test_the_cpu_topology_is_visible_inside_the_sandbox(argv):
    """MediaPipe links tcmalloc, which reads the CPU list from sysfs and calls
    abort() when it cannot. The submission dies with SIGABRT after loading, forty
    seconds in, and the message names tcmalloc rather than a missing mount."""
    destinations = {destination for _kind, _source, destination in _binds(argv)}
    assert "/sys/devices/system/cpu" in destinations, (
        "without the CPU topology, any submission using MediaPipe aborts on load"
    )


# ---------------------------------------------------------------------------
# GPU exposure
# ---------------------------------------------------------------------------

def test_a_host_with_no_gpu_refuses_to_run_submissions(monkeypatch):
    """Not a fallback to CPU. Every submission would exceed the wall-clock
    budget and be rejected for this host's missing hardware."""
    monkeypatch.setattr(ex.glob, "glob", lambda pattern: [])
    with pytest.raises(ex.SandboxUnavailable, match="resolves to 0"):
        ex._gpu_binds("auto")


def test_the_sandbox_exposes_exactly_the_protocol_device_count(monkeypatch):
    """The count is half the allocation. A validator that exposed every card it
    owned would give a submission several times what the network promised: which
    is what happened before spec 7: 189 GiB against a declared 80, because the
    cap read device 0 and the budget exceeded it, so nothing was capped at all.
    """
    monkeypatch.setattr(
        ex.glob, "glob",
        lambda pattern: [f"/dev/nvidia{i}" for i in range(4)],
    )
    monkeypatch.setattr(ex.Path, "exists", lambda self: True)
    argv = ex._gpu_binds("auto")
    exposed = [
        argv[i + 1] for i, token in enumerate(argv)
        if token == "--dev-bind" and argv[i + 1].rstrip("0123456789").endswith("nvidia")
    ]
    assert len(exposed) == C.SUBMISSION_GPU_COUNT, (
        f"the sandbox exposes {exposed}, but the protocol gives a submission "
        f"{C.SUBMISSION_GPU_COUNT}"
    )


def test_naming_the_wrong_number_of_devices_is_refused(monkeypatch):
    """Which cards is the operator's choice; how many is not."""
    monkeypatch.setattr(ex.Path, "exists", lambda self: True)
    with pytest.raises(ex.SandboxUnavailable, match="exactly"):
        ex._gpu_binds("0,1")


def test_the_device_count_reaches_the_runner(argv):
    """The runner refuses to start if the sandbox exposes a different number, so
    it has to be told what to expect."""
    settings = {
        argv[i + 1]: argv[i + 2] for i, token in enumerate(argv) if token == "--setenv"
    }
    assert settings["SIGNET_GPU_COUNT"] == str(C.SUBMISSION_GPU_COUNT)
    assert settings["SIGNET_VRAM_GIB"] == str(C.SUBMISSION_VRAM_GIB)


def test_the_gpu_binds_include_the_control_nodes(monkeypatch, tmp_path):
    """A GPU character device with no control node cannot open a context, so a
    sandbox with only /dev/nvidia0 has a GPU it cannot use."""
    monkeypatch.setattr(ex.glob, "glob", lambda pattern: (
        ["/dev/nvidia0"] if "nvidia[0-9]" in pattern else ["/dev/nvidia0"]
    ))
    monkeypatch.setattr(ex.Path, "exists", lambda self: True)
    argv = ex._gpu_binds("all")
    assert "/dev/nvidiactl" in argv
    assert "/dev/nvidia-uvm" in argv


# ---------------------------------------------------------------------------
# No container runtime, anywhere
# ---------------------------------------------------------------------------

def test_nothing_in_the_package_shells_out_to_a_container_runtime():
    """The sandbox is built from namespaces. A stray `docker run` would work on
    a developer's machine and fail on a validator that never installed it: and
    it would fail as an abstention, which is quiet."""
    offenders = []
    for path in sorted((ROOT / "signet").rglob("*.py")) + sorted((ROOT / "neurons").rglob("*.py")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            for tool in ("docker", "podman", "nerdctl"):
                if f'"{tool}"' in line or f"'{tool}'" in line:
                    offenders.append(f"{path.relative_to(ROOT)}:{number}")
    assert not offenders, f"a container runtime is invoked from {offenders}"


def test_the_sandbox_needs_only_tools_min_compute_asks_for():
    """An operator provisions from min_compute.yml. A tool the executor needs and
    that file does not name is a validator that installs everything it was told
    to and still cannot run a round."""
    required = yaml.safe_load((ROOT / "min_compute.yml").read_text(encoding="utf-8"))
    declared = " ".join(required["validator"]["software"])
    for tool in ("bwrap", "unshare"):
        source = " ".join(("bubblewrap" if tool == "bwrap" else "util-linux", tool))
        assert any(word in declared for word in source.split()), (
            f"the executor requires {tool!r} but min_compute.yml does not ask for it"
        )


def test_a_runtime_built_from_a_non_system_interpreter_still_resolves(tmp_path):
    """A virtual environment is not self-contained. `bin/python3` is a symlink to
    the interpreter it was built from and the standard library is found through
    `pyvenv.cfg`, so a runtime provisioned with pyenv, conda or a hosted tool
    cache has neither inside a sandbox rooted at /usr.

    The failure is `execvp .../bin/python3: No such file or directory`, which
    reads as a missing file rather than a missing mount. Found in CI, where the
    runner's python came from /opt/hostedtoolcache.
    """
    prefix = tmp_path / "hostedtoolcache" / "Python" / "3.10.21" / "x64"
    (prefix / "bin").mkdir(parents=True)
    root = tmp_path / "runtime"
    (root / "env").mkdir(parents=True)
    (root / "env" / "pyvenv.cfg").write_text(
        f"home = {prefix}/bin\nversion = 3.10.21\n", encoding="utf-8"
    )
    assert ex._interpreter_binds(root) == ["--ro-bind", str(prefix), str(prefix)]


def test_a_system_interpreter_needs_no_extra_bind(tmp_path):
    """The common case adds nothing: /usr is already the sandbox root."""
    root = tmp_path / "runtime"
    (root / "env").mkdir(parents=True)
    (root / "env" / "pyvenv.cfg").write_text(
        "home = /usr/bin\nversion = 3.10.12\n", encoding="utf-8"
    )
    assert ex._interpreter_binds(root) == []


def test_a_runtime_whose_interpreter_is_gone_is_refused_not_run(tmp_path):
    """Deleting the interpreter a runtime was built from is an operator error
    with a fix. Discovering it as ENOENT inside the sandbox is the same error
    with the fix hidden."""
    root = tmp_path / "runtime"
    (root / "env").mkdir(parents=True)
    (root / "env" / "pyvenv.cfg").write_text(
        "home = /nonexistent/python/bin\nversion = 3.10.0\n", encoding="utf-8"
    )
    with pytest.raises(ex.SandboxUnavailable, match="does not exist"):
        ex._interpreter_binds(root)


def test_a_runtime_with_no_pyvenv_cfg_is_refused_not_run(tmp_path):
    """The same failure with the cause one level further out. Returning no binds
    and letting bwrap try produces `execvp .../bin/python3: No such file or
    directory`, which is the message this function exists to prevent."""
    root = tmp_path / "runtime"
    (root / "env").mkdir(parents=True)
    with pytest.raises(ex.SandboxUnavailable, match="pyvenv.cfg"):
        ex._interpreter_binds(root)


def test_a_pyvenv_cfg_declaring_no_home_is_refused_not_run(tmp_path):
    """A truncated or hand-edited config. There is nothing to bind and no way to
    know it, so it says so rather than binding nothing."""
    root = tmp_path / "runtime"
    (root / "env").mkdir(parents=True)
    (root / "env" / "pyvenv.cfg").write_text("version = 3.12.0\n", encoding="utf-8")
    with pytest.raises(ex.SandboxUnavailable, match="no `home`"):
        ex._interpreter_binds(root)
