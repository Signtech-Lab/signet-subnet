"""The README is the repository's only document, and it must describe the
mechanism the code runs without describing the evaluation data.

Every value it quotes is a rule a miner or validator acts on, so a quoted value
that drifts from the code fails here. Where the evaluation clips come from, and
how a round's clips are chosen, stay out of it: that is the owner's, not part
of what miners and validators need to run.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from signet.common import constants as C

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"

#: Generated or vendored trees, not documentation.
SKIPPED_DIRS = {".venv", "node_modules", "state", ".git", ".pytest_cache", ".ruff_cache"}

#: Every markdown file in the tree; the test below keeps it to the README.
DOCS = sorted(
    path for path in ROOT.rglob("*.md")
    if not any(part in SKIPPED_DIRS for part in path.relative_to(ROOT).parts)
)

#: Module and script docstrings are documentation too, read by whoever is about
#: to run the thing.
CODE_DOCSTRINGS = sorted(
    path for path in [*(ROOT / "scripts").rglob("*.py"),
                      *(ROOT / "signet").rglob("*.py"),
                      *(ROOT / "neurons").rglob("*.py")]
    if "__pycache__" not in path.parts
)


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def corpus(paths: list[Path] | None = None) -> str:
    return "\n".join(text(path) for path in (paths or DOCS))


def lines(paths: list[Path] | None = None):
    for path in paths or DOCS:
        for number, line in enumerate(text(path).splitlines(), 1):
            yield path, number, line


def where(path: Path, number: int) -> str:
    return f"{path.relative_to(ROOT)}:{number}"


def as_number(written: str) -> float:
    return float(written.replace(",", "").replace("_", ""))


def _settings():
    from signet.submission import settings

    return settings


# ---------------------------------------------------------------------------
# The scoring values: settings defaults and the constants behind them
# ---------------------------------------------------------------------------

#: `name` (default X). Prose wraps, so the phrase may span a line break.
DEFAULT_PHRASE = re.compile(r"`([a-z_]+)`\s*\(default\s+([0-9][0-9,]*(?:\.[0-9]+)?)")


def quoted_defaults() -> dict[str, set[float]]:
    found: dict[str, set[float]] = {}
    for path in DOCS:
        for name, value in DEFAULT_PHRASE.findall(text(path)):
            found.setdefault(name, set()).add(as_number(value))
    return found


def test_every_quoted_settings_default_is_the_real_one():
    """`name` (default X) is how the docs state an owner setting. Each one has to
    be the default validators fall back to."""
    defaults = {name: value for name, value in _settings().DEFAULTS.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)}
    quoted = quoted_defaults()
    wrong = {
        name: sorted(values)
        for name, values in quoted.items()
        if name in defaults and values != {float(defaults[name])}
    }
    assert not wrong, (
        f"docs quote these defaults {wrong}; the code's are "
        f"{ {name: defaults[name] for name in wrong} }"
    )


def _constant_namespace() -> dict[str, object]:
    from signet.evaluation import scores
    from signet.model import config

    namespace: dict[str, object] = {}
    for module in (scores, config, C):
        namespace.update({k: v for k, v in vars(module).items() if k.isupper()})
    return namespace


def test_every_constant_quoted_with_a_value_has_that_value():
    """`NAME` (value), `NAME` is value, `NAME` = value: each must be the code's."""
    phrase = re.compile(
        r"`([A-Z][A-Z0-9_]*)`\s*(?:\(\s*(?:UID\s+)?|is\s+|=\s*)(-?[0-9][0-9,_]*(?:\.[0-9]+)?)\b"
    )
    namespace = _constant_namespace()
    unknown, wrong = [], []
    for path, number, line in lines():
        for name, value in phrase.findall(line):
            if name not in namespace:
                unknown.append(f"{where(path, number)}: {name}")
                continue
            actual = namespace[name]
            if not isinstance(actual, (int, float)) or as_number(value) != float(actual):
                wrong.append(f"{where(path, number)}: {name} = {value}, code has {actual!r}")
    assert not unknown, f"docs quote constants the code does not define: {unknown}"
    assert not wrong, f"docs quote constants at the wrong value: {wrong}"


# ---------------------------------------------------------------------------
# Mechanisms that are gone
# ---------------------------------------------------------------------------

#: Each removed mechanism, by the words that only it used.
REMOVED = {
    "the grounding ratio": r"grounding (?:ratio|gate|floor|measurement)|G_canary",
    "the canary slice": r"\bcanary\b",
    "the qualifying pool": r"qualifying (?:pool|split|score|phase)",
    "the arena": r"\barena\b",
    "the old composite": r"\bS_(?:total|translation|generali[sz]ation|pose)\b",
    "the derangement test": r"derangement",
    "manifest commitments": r"manifest commitment|on-chain (?:manifest|commitment)|set_commitment"
                            r"|--manifest-uri",
    "runtime profiles": r"runtime[ -]profiles?|RUNTIME_PROFILES|torch\d+\.\d+-transformers\d+\.\d+",
    "provisioning": r"signet validator (?:provision|rehearse)|provision_runtime",
    "audit bundles": r"\bsignet audit\b|audit bundle|verify_audit_bundle",
    "local evaluation": r"\bsignet miner (?:eval|commit|publish)\b|local_eval\.py",
    "the sandbox": r"\bbwrap\b|bubblewrap",
    "Merkle proofs": r"\bmerkle\b",
    "the VRAM budget": r"VRAM budget|SUBMISSION_VRAM_GIB",
    "the compute budget": r"compute per second of video|load allowance|WALLCLOCK_BUDGET_RATIO",
    "rejection codes": r"\bR(?:0[1-9]|1[0-5])\b",
    "the reference model": r"reference_model/|signet\.pose",
    "containers": r"docker (?:pull|run|build)|podman |container image",
}


def test_no_document_still_describes_a_removed_mechanism():
    offenders = []
    for label, pattern in REMOVED.items():
        rule = re.compile(pattern, re.IGNORECASE)
        offenders += [f"{where(path, number)} ({label})"
                      for path, number, line in lines() if rule.search(line)]
    assert not offenders, f"docs still describe removed mechanisms: {offenders}"


def test_bleurt_is_not_part_of_the_score():
    offenders = [where(path, number) for path, number, line in lines()
                 if re.search(r"BLEURT", line, re.IGNORECASE)]
    assert not offenders, f"BLEURT is named in the docs: {offenders}"


# ---------------------------------------------------------------------------
# Generic checks: weights, commands, paths, extras
# ---------------------------------------------------------------------------

def _tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout.split()


def test_the_repository_ships_no_model_weights():
    """A clone gives a miner the mechanism and the contract, never a model.

    Trained weights are what the subnet exists to produce. Shipping one would pay
    every miner to resubmit the same file.
    """
    weight_suffixes = (
        ".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".tflite", ".gguf", ".task", ".bin",
    )
    shipped = [f for f in _tracked_files() if f.lower().endswith(weight_suffixes)]
    assert not shipped, f"model weights are tracked in this repository: {shipped}"


def test_gitignore_refuses_weights_anywhere_in_the_tree():
    """Not only absent, unable to be added by accident: `git add -A` after a
    training run is how a checkpoint gets published."""
    for candidate in (
        "model.safetensors", "models/x.safetensors", "signet/x.pt", "state/init/g.safetensors",
        "x.ckpt", "nested/deep/adapter.gguf", "extractors/dinov2hand.pth",
    ):
        result = subprocess.run(["git", "check-ignore", "-q", candidate], cwd=ROOT,
                                capture_output=True)
        assert result.returncode == 0, f"a weight file at {candidate} would not be ignored"


def test_no_document_tells_anyone_to_run_a_bare_script():
    """There is one entry point. `python scripts/x.py` sends a reader around the
    CLI to a path that exists only in a git checkout."""
    offenders = [where(path, number) for path, number, line in lines()
                 if re.search(r"python3?\s+(scripts|neurons)/\S+\.py", line)]
    assert not offenders, f"docs invoke a script directly instead of the CLI: {offenders}"


def test_every_cli_command_the_docs_mention_exists():
    """A renamed subcommand the docs still name fails in front of the person
    following the instructions."""
    from signet import cli

    known = {
        f"signet {group} {command.name}"
        for group, (_summary, commands) in cli.GROUPS.items()
        for command in commands
    }
    mentioned = set()
    for path in DOCS:
        mentioned.update(re.findall(r"signet (?:miner|validator|audit|owner) [a-z-]+", text(path)))
    assert mentioned, "no document names a command; the check would be vacuous"
    unknown = sorted(mentioned - known)
    assert not unknown, f"docs name commands the CLI does not offer: {unknown}"


def test_no_module_describes_a_container_it_no_longer_uses():
    """A docstring is what the person about to run the thing reads. History is
    fine; present tense about a container that is gone is not."""
    removed = re.compile(r"pull the (?:runtime )?image|pulls the image|docker (?:run|pull|build)",
                         re.IGNORECASE)
    past = re.compile(r"\b(spec \d\b|earlier|used to|was a|dropped|removed|no longer|replaced"
                      r"|instead of)\b", re.IGNORECASE)
    offenders = []
    for path in CODE_DOCSTRINGS:
        source = text(path).splitlines()
        for number, line in enumerate(source, 1):
            if removed.search(line):
                window = " ".join(source[max(0, number - 3):number + 2])
                if not past.search(window):
                    offenders.append(f"{where(path, number)}: {line.strip()}")
    assert not offenders, f"code prose still describes the container era: {offenders}"


def test_no_module_docstring_points_at_a_path_that_is_gone():
    """Docstrings cite files by path, and those paths rot silently: nothing
    imports a string."""
    referenced = re.compile(r"`((?:scripts|signet|neurons|runtime|docs|tests)/[\w./-]+?)`")
    offenders = []
    for path in CODE_DOCSTRINGS:
        for number, line in enumerate(text(path).splitlines(), 1):
            for target in referenced.findall(line):
                clean = target.rstrip(".")
                if "*" in clean or clean.endswith("/"):
                    continue
                if not (ROOT / clean).exists():
                    offenders.append(f"{where(path, number)}: {clean}")
    assert not offenders, f"code prose cites paths that do not exist: {offenders}"


def test_no_document_points_at_a_path_that_is_gone():
    """The same for the docs: a cited file a reader cannot open."""
    referenced = re.compile(r"`((?:scripts|signet|neurons|docs|tests)/[\w./-]+\.(?:py|md|json))`")
    offenders = [f"{where(path, number)}: {target}"
                 for path, number, line in lines()
                 for target in referenced.findall(line)
                 if not (ROOT / target).exists()]
    assert not offenders, f"docs cite paths that do not exist: {offenders}"


def test_every_extra_the_docs_tell_you_to_install_exists():
    """`pip install -e ".[x]"` on a name pyproject does not define warns rather
    than fails, so the reader gets an install missing exactly what the page was
    about to use."""
    import tomllib

    with open(ROOT / "pyproject.toml", "rb") as handle:
        defined = set(tomllib.load(handle)["project"]["optional-dependencies"])

    documented = set()
    for path in DOCS:
        for group in re.findall(r"pip install[^\n]*\[([a-z0-9,\s-]+)\]", text(path)):
            documented.update(name.strip() for name in group.split(",") if name.strip())

    assert documented, "no extras found in the docs; the check would be vacuous"
    assert documented <= defined, (
        f"the docs install extras pyproject does not define: {sorted(documented - defined)}"
    )


# ---------------------------------------------------------------------------
# One document, and nothing in it about the evaluation data
# ---------------------------------------------------------------------------

def test_the_readme_is_the_only_document():
    others = [str(path.relative_to(ROOT)) for path in DOCS if path != README]
    assert not others, f"the README is the only document; also found {others}"


#: Words that would say where the evaluation clips come from or how a round's
#: clips are chosen.
EVAL_DATA_SOURCE = re.compile(
    r"data ?sets?\b|\bsplits?\b|sampl|\bseed\b|hmac"
    r"|\bdrawn?\b|\bpool\b|\b\d+ clips\b|corpus|corpora",
    re.IGNORECASE,
)


def test_the_readme_says_nothing_about_the_evaluation_data_source():
    offenders = [f"{where(path, number)}: {line.strip()}"
                 for path, number, line in lines()
                 if EVAL_DATA_SOURCE.search(line)]
    assert not offenders, f"the README describes the evaluation data: {offenders}"


def test_the_readme_covers_mining_and_validating():
    readme = text(README)
    for heading in ("## Miner guide", "## Validator guide"):
        assert heading in readme, f"the README has no {heading!r} section"
    for command in ("signet miner submit", "signet validator run", "signet validator copy"):
        assert command in readme, f"the README never shows {command}"
