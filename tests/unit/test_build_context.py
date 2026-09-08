"""The build context must not contain the held-out corpus.

The runtime image is built with the repository root as its context and pushed to
a public registry. `state/` sits in that root and holds the private clips and
`translations.tsv` — the certified references. Anything in the context can be
COPYed into a layer, and a published layer is `docker save` away from being read
by anyone.

Nothing enforced this. There was no `.dockerignore` at all, so every build
shipped 25GB to the daemon and the only thing standing between the corpus and a
public image was that no Dockerfile line happened to say `COPY . /app`.

These tests are about that line never being written, and about the allowlist
staying an allowlist.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKERIGNORE = ROOT / ".dockerignore"
RUNTIME_DOCKERFILE = ROOT / "docker" / "runtime" / "Dockerfile"


def _rules() -> list[str]:
    return [
        line.split("#")[0].strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.split("#")[0].strip()
    ]


def _copy_sources() -> list[str]:
    """Every path the runtime Dockerfile copies from the build context.

    ADD from a URL is not a context read and is skipped; ADD from a path is.
    """
    sources: list[str] = []
    for raw in RUNTIME_DOCKERFILE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        match = re.match(r"^(COPY|ADD)\s+(.*)$", line, re.IGNORECASE)
        if not match:
            continue
        parts = [p for p in match.group(2).split() if not p.startswith("--")]
        if len(parts) < 2:
            continue
        for source in parts[:-1]:
            if source.startswith(("http://", "https://")):
                continue
            sources.append(source)
    return sources


def test_the_dockerignore_is_an_allowlist():
    """`*` first, then exceptions. A denylist is one forgotten entry away from
    shipping whatever was added last week."""
    rules = _rules()
    assert rules, ".dockerignore is empty"
    assert rules[0] == "*", (
        f".dockerignore starts with {rules[0]!r}; it must exclude everything first "
        "and add back only what the build needs"
    )


def test_the_corpus_is_excluded_and_never_re_added():
    """`state/` is the whole asset. No `!state` may ever appear."""
    rules = _rules()
    assert "state/" in rules, "the private corpus directory is not excluded"
    readmitted = [r for r in rules if r.startswith("!") and "state" in r]
    assert not readmitted, f"the corpus is added back into the build context: {readmitted}"


def test_nothing_re_admits_weights_or_media():
    forbidden = ("mine", ".venv", "safetensors", ".pt", "mp4")
    readmitted = [
        r for r in _rules()
        if r.startswith("!") and any(f in r for f in forbidden)
    ]
    assert not readmitted, f"excluded content added back: {readmitted}"


def test_the_runtime_never_copies_the_whole_context():
    """`COPY . /app` would put the corpus in a public image. There is no
    legitimate reason for the runtime to copy the repository root."""
    whole = [s for s in _copy_sources() if s in {".", "./", "/", "*"}]
    assert not whole, (
        f"the runtime Dockerfile copies the entire build context ({whole}); "
        "the context contains the held-out corpus"
    )


def test_everything_the_runtime_copies_is_allowlisted():
    """A path the Dockerfile copies but the allowlist excludes fails the build.
    Better to fail here, where the message says why."""
    allowed = {r.lstrip("!").rstrip("/") for r in _rules() if r.startswith("!")}
    for source in _copy_sources():
        top = source.strip("./").split("/")[0]
        assert any(a == top or a.startswith(f"{top}/") or source.strip("./").startswith(a)
                   for a in allowed), (
            f"the runtime Dockerfile copies {source!r}, which .dockerignore excludes; "
            "add an explicit '!' rule for it"
        )


def test_the_ignore_file_covers_the_repository_root():
    """Docker reads .dockerignore from the context root, not from beside the
    Dockerfile. A copy in docker/runtime/ would be silently ignored."""
    assert DOCKERIGNORE.is_file(), ".dockerignore must sit at the context root"
    stray = ROOT / "docker" / "runtime" / ".dockerignore"
    assert not stray.is_file(), (
        "a .dockerignore beside the Dockerfile has no effect and gives false "
        "confidence; the build context root is the repository root"
    )
