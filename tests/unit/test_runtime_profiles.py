"""The runtime every submission executes in must be a real, pullable image.

This file exists because of a specific near-miss. `RUNTIME_PROFILES` shipped for
weeks holding `sha256:` followed by sixty-four zeros — a placeholder nobody
noticed, because every rehearsal pointed at a locally built image through
`SandboxConfig.image_overrides` and never exercised the constant. On mainnet
that digest would have failed to pull for every submission in every round.

The failure was handled correctly once it happened (a pull failure raises into
the round's infrastructure path, so validators abstain rather than charging
miners for it), which is precisely what made it survivable and invisible. These
tests make it loud instead.

Everything here is offline and structural. Whether a digest actually resolves in
the registry is a network fact, checked by the `runtime-digest` CI job.
"""

from __future__ import annotations

import re

from signet.common import constants as C

_REFERENCE = re.compile(r"^(?P<repo>[a-z0-9./_-]+)@sha256:(?P<digest>[0-9a-f]{64})$")


def test_every_profile_is_pinned_by_digest():
    """A tag can be moved after a round freezes; a digest cannot."""
    for profile, reference in C.RUNTIME_PROFILES.items():
        assert _REFERENCE.match(reference), (
            f"profile {profile!r} is not pinned by digest: {reference!r}"
        )


def test_no_profile_carries_a_placeholder_digest():
    """The exact bug: a digest that parses, resolves to nothing, and reads as real."""
    for profile, reference in C.RUNTIME_PROFILES.items():
        digest = _REFERENCE.match(reference).group("digest")
        assert len(set(digest)) > 4, (
            f"profile {profile!r} carries a placeholder digest ({digest[:16]}...); "
            "no validator could pull it"
        )


def test_the_default_runtime_is_one_of_the_offered_profiles():
    """A manifest naming no runtime gets the default. If that default is not
    offered, every such submission is unscoreable for a reason the miner cannot
    see in their own manifest."""
    assert C.DEFAULT_RUNTIME in C.RUNTIME_PROFILES, (
        f"DEFAULT_RUNTIME {C.DEFAULT_RUNTIME!r} is not among "
        f"{sorted(C.RUNTIME_PROFILES)}"
    )


def test_profile_names_describe_what_the_image_pins():
    """The name is what a miner reads to decide whether their model will load.
    `torch2.4-transformers4.44` promising torch 2.5 would be a trap."""
    requirements = (
        C.__file__.rsplit("/signet/", 1)[0] + "/docker/runtime/requirements.txt"
    )
    with open(requirements, encoding="utf-8") as fh:
        pins = dict(
            line.split("#")[0].strip().split("==")
            for line in fh
            if "==" in line.split("#")[0]
        )
    for profile in C.RUNTIME_PROFILES:
        for part in profile.split("-"):
            package = re.match(r"^([a-z_]+)([0-9.]+)$", part)
            if not package:
                continue
            name, version = package.groups()
            assert name in pins, f"profile {profile!r} names {name!r}, which the runtime does not install"
            assert pins[name].startswith(version), (
                f"profile {profile!r} promises {name} {version}, "
                f"but the runtime installs {pins[name]}"
            )
