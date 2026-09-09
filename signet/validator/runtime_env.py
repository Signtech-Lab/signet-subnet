"""The environment a submission executes in, and how a validator proves it has
the right one.

Every submission in a round must execute against the same libraries, or the
round measures the validator's install rather than the miner's model. Through
spec 5 that was a container image pinned by digest: the validator pulled it, the
registry vouched for the bytes, and the pin lived in
``constants.RUNTIME_PROFILES``.

Spec 6 removes the container. What a profile names now is a **fully pinned
Python environment**, built from a lock file in ``runtime/<profile>/`` that lists
every package including transitive ones, and ``RUNTIME_PROFILES`` pins the
SHA-256 of that lock. The sandbox binds the provisioned environment read-only at
a fixed path and runs its interpreter.

The trade, stated plainly because it is the one thing that got weaker: an image
digest covered the whole userland, libc, ffmpeg, the CUDA runtime, the
interpreter build. A lock digest covers the Python packages and the interpreter's
minor version. Two validators on the same lock and different distributions are
running the same libraries but not the same bytes underneath them.

Two things stand in for what the digest used to give:

* **The check is against what is installed, not what was pulled.** ``verify``
  asks the provisioned interpreter what it actually has and compares it to the
  lock, so an environment that drifted after provisioning fails. A pulled image
  digest could not detect drift because there was nothing to drift; here there
  is, so it is checked every round.
* **Divergence is recorded, not merely prevented.** The environment digest goes
  into the round record beside the scoring environment, so two validators that
  disagree about a submission can be shown to have disagreed about their
  environments, months later, from the published record alone.

Numbers that decide scores are computed by the *validator*, not in here: see
``constraints.txt`` and ``signet.scoring.environment``. This file governs what
the submission runs in.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from signet.common import constants as C

#: Where the runtime is bound inside the sandbox. Fixed, and identical on every
#: validator, for two reasons: a traceback from a submission is compared between
#: runs and published in the audit bundle, so it must not carry a validator's
#: host paths; and the interpreter a model sees should not depend on where an
#: operator happened to provision it.
RUNTIME_MOUNT = "/opt/signet-runtime"

#: Lock files, one directory per profile. Overridable for an installed package,
#: where the repository tree is not on disk next to the module.
RUNTIME_DIR = Path(
    os.environ.get("SIGNET_RUNTIME_DIR")
    or Path(__file__).resolve().parents[2] / "runtime"
)

#: Header line a lock file declares its interpreter with, e.g. ``# python: 3.10``.
_PYTHON_HEADER = re.compile(r"^#\s*python:\s*(\d+\.\d+)\s*$", re.MULTILINE)
_REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;#]+)")


class RuntimeEnvError(RuntimeError):
    """The runtime environment is missing, mismatched, or unreadable.

    Always the validator's own fault, never a submission's: a miner names a
    profile the network offers and has no way to influence whether this host
    provisioned it.
    """


def default_runtime_root() -> Path:
    """Where provisioned environments live, one directory per profile."""
    return Path(
        os.environ.get("SIGNET_RUNTIME_ROOT") or Path.home() / ".signet" / "runtimes"
    )


def lock_path(profile: str) -> Path:
    return RUNTIME_DIR / profile / "requirements.lock"


def read_lock(profile: str) -> str:
    path = lock_path(profile)
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeEnvError(
            f"no lock file for runtime profile {profile!r} at {path.name}: {exc}"
        ) from None


def lock_digest(profile: str) -> str:
    """SHA-256 of the lock file's bytes, what ``RUNTIME_PROFILES`` pins.

    Raw bytes rather than a normalised form, deliberately. Any edit at all
    changes the digest and therefore requires a new profile name, which is the
    same discipline the image digest imposed: the environment every submission
    runs in does not change quietly.
    """
    return hashlib.sha256(read_lock(profile).encode("utf-8")).hexdigest()


def required_python(profile: str) -> str:
    """The interpreter minor version the lock was resolved for."""
    match = _PYTHON_HEADER.search(read_lock(profile))
    if match is None:
        raise RuntimeEnvError(
            f"the lock for {profile!r} declares no interpreter; it needs a "
            "'# python: X.Y' header, because wheels and defaults differ by "
            "interpreter version and the lock is only reproducible against one"
        )
    return match.group(1)


def canonical_name(name: str) -> str:
    """PEP 503 normalisation, so ``opencv_python`` and ``opencv-python`` agree."""
    return re.sub(r"[-_.]+", "-", name).lower()


def locked_packages(profile: str) -> dict[str, str]:
    """Every package the lock pins, canonically named."""
    packages: dict[str, str] = {}
    for line in read_lock(profile).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = _REQUIREMENT.match(line)
        if match is None:
            raise RuntimeEnvError(
                f"the lock for {profile!r} has an unpinned or unparseable "
                f"requirement: {line!r}. Every line must be 'name==version'; a "
                "floating dependency is exactly what the lock exists to exclude"
            )
        packages[canonical_name(match.group(1))] = match.group(2)
    if not packages:
        raise RuntimeEnvError(f"the lock for {profile!r} pins nothing")
    return packages


def package_digest(packages: dict[str, str]) -> str:
    """Digest over a package set. The same function for locked and installed."""
    body = "\n".join(f"{name}=={packages[name]}" for name in sorted(packages))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


#: A provisioned profile holds two things: the virtual environment, and the
#: assets the environment cannot fetch at run time because the sandbox has no
#: network. Both live under the profile root, which is bound into the sandbox as
#: a single read-only tree.
ENV_SUBDIR = "env"
ASSET_SUBDIR = "assets"


def interpreter(root: Path) -> Path:
    """The provisioned environment's interpreter."""
    return Path(root) / ENV_SUBDIR / "bin" / "python3"


#: Files baked into the profile, pinned by SHA-256, fetched at provisioning time
#: precisely because they cannot be fetched at run time: the sandbox has no
#: network, so a library that downloads a model on first use would be an R07
#: rejection for every submission that touched it.
#:
#: The MediaPipe Holistic bundle is the network's, offered to any submission that
#: wants keypoints internally. It is not scored: pose stopped being a component
#: in spec 4, and it is not charged against any miner.
ASSETS: dict[str, tuple[str, str]] = {
    "holistic_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/holistic_landmarker"
        "/holistic_landmarker/float16/1/holistic_landmarker.task",
        "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8",
    ),
}


def asset_path(root: Path, name: str) -> Path:
    return Path(root) / ASSET_SUBDIR / name


def verify_assets(root: Path) -> tuple[bool, str]:
    """Are the profile's pinned assets present and unmodified?"""
    problems: list[str] = []
    for name, (_url, expected) in ASSETS.items():
        path = asset_path(root, name)
        if not path.is_file():
            problems.append(f"{name} is missing")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            problems.append(f"{name} hashes to {digest[:12]}..., expected {expected[:12]}...")
    if problems:
        return False, "; ".join(problems)
    return True, f"{len(ASSETS)} asset(s) verified"


def installed_packages(root: Path) -> dict[str, str]:
    """Ask the provisioned interpreter what it actually has.

    Asked of the environment rather than read from a file it was built with:
    the failure this catches is an environment edited after provisioning, and a
    record of the build would still describe the build.
    """
    python = interpreter(root)
    if not python.is_file():
        raise RuntimeEnvError(f"no interpreter at {python}; the runtime is not provisioned")
    probe = (
        "import json;from importlib.metadata import distributions;"
        "print(json.dumps({d.metadata['Name']: d.version for d in distributions()"
        " if d.metadata['Name']}))"
    )
    # -I is load-bearing, not hygiene. Without it the working directory and
    # PYTHONPATH are on sys.path, so `importlib.metadata` reports anything with a
    # dist-info or egg-info lying around the caller's cwd as installed in the
    # runtime. It put `signet-subnet` into the first lock this repository
    # generated, and no local check caught it: the lock and the installed set
    # were both read the same wrong way, so they agreed with each other. CI
    # caught it, by trying to install the lock somewhere else.
    proc = subprocess.run(
        [str(python), "-I", "-c", probe],
        capture_output=True, text=True, timeout=300, cwd="/",
    )
    if proc.returncode != 0:
        raise RuntimeEnvError(
            f"the provisioned interpreter could not list its packages: "
            f"{proc.stderr.strip()[-400:]}"
        )
    try:
        raw = json.loads(proc.stdout)
    except ValueError as exc:
        raise RuntimeEnvError(f"unreadable package listing: {exc}") from None
    return {canonical_name(name): str(version) for name, version in raw.items()}


#: Packaging plumbing a lock does not pin and an environment always has. These
#: are how a virtual environment installs anything; pinning them would make the
#: digest depend on the version of pip that happened to build the environment,
#: and none of them is importable by a model at run time in a way that changes a
#: translation.
_TOOLCHAIN = frozenset({"pip", "setuptools", "wheel", "pkg-resources"})


def verify(profile: str, root: Path) -> tuple[bool, str]:
    """Does ``root`` hold exactly the environment ``profile`` names?

    Returns ``(ok, detail)``; the detail names what differs, because "runtime
    mismatch" alone leaves an operator with nothing to fix.
    """
    expected_digest = C.RUNTIME_PROFILES.get(profile)
    if expected_digest is None:
        return False, f"unknown runtime profile {profile!r}"
    actual_lock = lock_digest(profile)
    if actual_lock != expected_digest:
        return False, (
            f"the lock file for {profile!r} is not the one this spec pins "
            f"(constants say {expected_digest[:12]}..., the file hashes to "
            f"{actual_lock[:12]}...), this checkout's runtime and its constants "
            "disagree, so provisioning from it would run something other than "
            "what the network agreed to"
        )

    locked = locked_packages(profile)
    installed = {
        name: version
        for name, version in installed_packages(root).items()
        if name not in _TOOLCHAIN
    }
    if package_digest(locked) == package_digest(installed):
        assets_ok, assets_detail = verify_assets(root)
        if not assets_ok:
            return False, (
                f"packages match but assets do not: {assets_detail}. "
                "Re-provision with scripts/provision_runtime.py"
            )
        return True, (
            f"{len(locked)} packages, digest {package_digest(locked)[:12]}...; {assets_detail}"
        )

    missing = sorted(set(locked) - set(installed))
    extra = sorted(set(installed) - set(locked))
    wrong = sorted(
        f"{name} {installed[name]} != {locked[name]}"
        for name in set(locked) & set(installed)
        if installed[name] != locked[name]
    )
    parts = []
    if missing:
        parts.append(f"missing {', '.join(missing[:5])}")
    if extra:
        parts.append(f"unexpected {', '.join(extra[:5])}")
    if wrong:
        parts.append(f"wrong version: {'; '.join(wrong[:5])}")
    return False, (
        f"the environment at {root.name} does not match the {profile!r} lock, "
        + "; ".join(parts)
        + ". Re-provision with scripts/provision_runtime.py"
    )


def environment_digest(root: Path) -> str:
    """Digest of what is installed, for the round record.

    Recorded rather than only checked: it is how two validators that scored the
    same submission differently can be shown, later, to have run different
    environments.
    """
    installed = {
        name: version
        for name, version in installed_packages(root).items()
        if name not in _TOOLCHAIN
    }
    return package_digest(installed)
