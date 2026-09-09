"""The environment every submission executes in must be real, pinned and complete.

This file exists because of a specific near-miss. `RUNTIME_PROFILES` shipped for
weeks holding `sha256:` followed by sixty-four zeros, a placeholder nobody
noticed, because every rehearsal pointed at a locally built image and never
exercised the constant. On mainnet that digest would have failed for every
submission in every round.

The failure was handled correctly once it happened (an unusable runtime raises
into the round's infrastructure path, so validators abstain rather than charging
miners for it), which is precisely what made it survivable and invisible. These
tests make it loud instead.

Spec 6 replaced the image with a provisioned Python environment, so the pin is
now the SHA-256 of a dependency lock rather than an image digest. The class of
bug is unchanged (a pin that reads as real and names nothing) and so are these
tests. Everything here is offline and structural: whether a host has actually
provisioned the environment is a local fact, checked by
`scripts/provision_runtime.py --check`.
"""

from __future__ import annotations

import re
from pathlib import Path

from signet.common import constants as C
from signet.validator import runtime_env

_DIGEST = re.compile(r"^[0-9a-f]{64}$")


def test_every_profile_is_pinned_by_content_digest():
    """A version range resolves to different bytes on different days; a digest
    of the resolved lock cannot."""
    for profile, digest in C.RUNTIME_PROFILES.items():
        assert _DIGEST.match(digest), (
            f"profile {profile!r} is not pinned by a sha256 digest: {digest!r}"
        )


def test_no_profile_carries_a_placeholder_digest():
    """The exact bug: a digest that parses, matches nothing, and reads as real."""
    for profile, digest in C.RUNTIME_PROFILES.items():
        assert len(set(digest)) > 4, (
            f"profile {profile!r} carries a placeholder digest ({digest[:16]}...); "
            "no validator could provision it"
        )


def test_every_pin_matches_the_lock_in_this_checkout():
    """The check the image digest could not do.

    A pulled digest either resolved or did not; there was nothing on disk to
    disagree with it. A lock file can drift from the constant that pins it, and
    then a validator provisions an environment the network never agreed to: so
    the two are compared here rather than at the moment a round depends on it.
    """
    for profile, digest in C.RUNTIME_PROFILES.items():
        assert runtime_env.lock_path(profile).is_file(), (
            f"profile {profile!r} is pinned but has no lock file at "
            f"runtime/{profile}/requirements.lock"
        )
        assert runtime_env.lock_digest(profile) == digest, (
            f"profile {profile!r}: constants pin {digest[:12]}... but the lock file "
            f"hashes to {runtime_env.lock_digest(profile)[:12]}..."
        )


def test_every_lock_is_a_complete_pin():
    """A lock with one floating dependency is not a lock.

    The whole claim is that two validators verifying the same digest installed
    the same packages. One `>=` and that claim is false for whatever the
    resolver picked that day.
    """
    for profile in C.RUNTIME_PROFILES:
        packages = runtime_env.locked_packages(profile)
        assert len(packages) > 10, (
            f"profile {profile!r} pins only {len(packages)} packages; a transitive "
            "closure of torch and transformers is far larger, so this is a direct "
            "dependency list rather than a lock"
        )
        # locked_packages raises on anything that is not name==version, so
        # reaching here means every line is an exact pin.


def test_every_lock_declares_its_interpreter():
    """Wheels and library defaults differ between interpreter versions, so a
    lock resolved for 3.10 is not a description of a 3.12 environment."""
    for profile in C.RUNTIME_PROFILES:
        assert re.match(r"^\d+\.\d+$", runtime_env.required_python(profile))


def test_the_default_runtime_is_one_of_the_offered_profiles():
    """A manifest naming no runtime gets the default. If that default is not
    offered, every such submission is unscoreable for a reason the miner cannot
    see in their own manifest."""
    assert C.DEFAULT_RUNTIME in C.RUNTIME_PROFILES, (
        f"DEFAULT_RUNTIME {C.DEFAULT_RUNTIME!r} is not among "
        f"{sorted(C.RUNTIME_PROFILES)}"
    )


def test_profile_names_describe_what_the_environment_installs():
    """The name is what a miner reads to decide whether their model will load.
    `torch2.4-transformers4.44` promising torch 2.5 would be a trap."""
    for profile in C.RUNTIME_PROFILES:
        installed = runtime_env.locked_packages(profile)
        for part in profile.split("-"):
            package = re.match(r"^([a-z_]+)([0-9.]+)$", part)
            if not package:
                continue
            name, version = package.groups()
            canonical = runtime_env.canonical_name(name)
            assert canonical in installed, (
                f"profile {profile!r} names {name!r}, which the environment "
                "does not install"
            )
            assert installed[canonical].startswith(version), (
                f"profile {profile!r} promises {name} {version}, "
                f"but the environment installs {installed[canonical]}"
            )


def test_every_profile_pins_the_assets_it_cannot_fetch_at_run_time():
    """The sandbox has no network, so anything a library would download on
    first use has to be present and hash-pinned before the round starts."""
    for name, (url, digest) in runtime_env.ASSETS.items():
        assert url.startswith("https://"), f"asset {name} is not fetched over TLS"
        assert _DIGEST.match(digest), f"asset {name} is not pinned by sha256"


def test_the_lock_is_reachable_from_the_installed_package():
    """`runtime_env` finds the lock relative to itself. If that relationship
    breaks, every validator fails to verify its runtime at once."""
    assert runtime_env.RUNTIME_DIR.is_dir(), (
        f"no runtime directory at {runtime_env.RUNTIME_DIR}"
    )
    assert Path(runtime_env.lock_path(C.DEFAULT_RUNTIME)).is_file()


def test_no_lock_contains_the_subnet_package_or_a_local_project():
    """The runtime is the environment a submission runs in; the subnet package is
    bound into the sandbox as a directory, deliberately, so the validator's own
    current code is what a submission imports.

    This exists because the first lock this repository generated contained
    `signet-subnet==0.1.0`. `installed_packages` probed the runtime with
    `python -c`, which puts the working directory on `sys.path`, so
    `importlib.metadata` reported the repository's own egg-info as a package
    installed in the runtime. Nothing local caught it: the lock and the installed
    set were read through the same function, so they agreed. It failed the moment
    CI tried to install the lock on a machine where no such distribution exists.
    """
    for profile in C.RUNTIME_PROFILES:
        packages = runtime_env.locked_packages(profile)
        assert "signet-subnet" not in packages, (
            f"the {profile!r} lock pins signet-subnet, which is not on any index; "
            "provisioning fails everywhere except the machine that generated it"
        )
        assert "signet" not in packages
