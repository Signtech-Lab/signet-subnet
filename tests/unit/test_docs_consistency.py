"""The documentation must describe the mechanism the code runs.

Every number in the docs is a rule a miner reads before spending a week of
compute, or a validator reads before trusting a score. Prose drifts from code
silently: nothing fails, the tests stay green, and the first person to notice is
someone who lost a round to a value the docs never mentioned.

So the numbers are asserted here rather than reviewed by eye. A change to a
constant or a settings default that leaves the docs behind fails with the file
that still disagrees. The checks look for the phrases the docs use to state a
value (`name` (default X), a constant followed by its value, the clip-score
formula), so a value that appears only in passing is not mistaken for the rule.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from signet.common import constants as C

ROOT = Path(__file__).resolve().parents[2]

#: CHANGELOG.md is the only exclusion: it records what each release changed, so
#: it names mechanisms that are gone by design. Every other markdown file in the
#: tree describes the subnet as it is now.
HISTORY = {"CHANGELOG.md"}

#: Generated or vendored trees, not documentation.
SKIPPED_DIRS = {".venv", "node_modules", "state", ".git", ".pytest_cache"}

#: Every markdown file, not just `docs/`: a scope of `docs/` and the README once
#: missed other READMEs that quoted the same values.
DOCS = sorted(
    path for path in ROOT.rglob("*.md")
    if path.name not in HISTORY
    and not any(part in SKIPPED_DIRS for part in path.relative_to(ROOT).parts)
)

#: The pages someone follows to run a miner or a validator, or to check a score.
OPERATIONAL = [ROOT / "README.md", ROOT / "docs" / "miner.md",
               ROOT / "docs" / "validator.md", ROOT / "docs" / "protocol.md"]

#: Module and script docstrings are documentation too, read by whoever is about
#: to run the thing.
CODE_DOCSTRINGS = sorted(
    path for path in [*(ROOT / "scripts").rglob("*.py"),
                      *(ROOT / "signet").rglob("*.py"),
                      *(ROOT / "neurons").rglob("*.py")]
    if "__pycache__" not in path.parts
)

#: Clips in one round. The owner's API sets the count when it builds a round's
#: evaluation data; this repository only reads it from the signed manifest, so
#: there is no constant to import. Changing it is a mechanism change, and this
#: is the line to update with the docs.
CLIPS_PER_ROUND = 30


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


def test_the_core_scoring_settings_are_stated_with_their_defaults():
    """A miner cannot plan around a time limit or a tie rule the docs never give a
    value for."""
    quoted = quoted_defaults()
    core = ("eval_time_limit_seconds", "score_weight_metricx", "tie_epsilon",
            "max_translation_bytes", "same_output_limit", "min_winning_score")
    missing = [name for name in core if name not in quoted]
    assert not missing, f"no document states the default of {missing}"


def test_the_eval_time_limit_is_quoted_exactly():
    quoted = quoted_defaults().get("eval_time_limit_seconds", set())
    assert quoted == {float(C.EVAL_TIME_LIMIT_SECONDS)}, (
        f"docs quote time limits {sorted(quoted)}, the code's is {C.EVAL_TIME_LIMIT_SECONDS} s"
    )
    assert _settings().SCORING_DEFAULTS["eval_time_limit_seconds"] == C.EVAL_TIME_LIMIT_SECONDS
    readme = DEFAULT_PHRASE.findall(text(ROOT / "README.md"))
    assert ("eval_time_limit_seconds", f"{C.EVAL_TIME_LIMIT_SECONDS}") in readme, (
        "the README does not state the time limit a model runs under"
    )


def test_the_tie_rule_is_quoted_exactly():
    quoted = quoted_defaults().get("tie_epsilon", set())
    assert quoted == {C.TIE_EPSILON}, (
        f"docs quote tie_epsilon {sorted(quoted)}, the code's is {C.TIE_EPSILON}"
    )
    assert _settings().SCORING_DEFAULTS["tie_epsilon"] == C.TIE_EPSILON


def test_the_settings_tables_match_the_code():
    """docs/protocol.md lists every scoring and evaluation-data setting, the
    numeric ones with their default and bounds. Validators enforce the bounds,
    so a wrong row misstates what the owner can do."""
    settings = _settings()
    doc = text(ROOT / "docs" / "protocol.md")
    row = re.compile(
        r"^\| `(\w+)` \| ([0-9][0-9.,]*) \| ([0-9][0-9.,]*) to ([0-9][0-9.,]*) \|", re.M
    )
    rows = {name: (as_number(d), as_number(lo), as_number(hi)) for name, d, lo, hi in row.findall(doc)}
    assert rows, "no settings table found in docs/protocol.md"
    fields = set(settings.SCORING_FIELDS) | set(settings.EVAL_FIELDS)
    bounds = {**settings.BOUNDS, **settings.FLOAT_BOUNDS}

    unknown = sorted(set(rows) - fields)
    assert not unknown, f"docs/protocol.md lists settings the code does not have: {unknown}"
    missing = sorted((fields & set(bounds)) - set(rows))
    assert not missing, f"docs/protocol.md leaves out numeric settings: {missing}"
    named = set(re.findall(r"^\| `(\w+)` \|", doc, re.M))
    unnamed = sorted(fields - named)
    assert not unnamed, f"docs/protocol.md has no row for: {unnamed}"

    wrong = []
    for name, (default, low, high) in rows.items():
        expected = (float(settings.DEFAULTS[name]),
                    float(bounds[name][0]), float(bounds[name][1]))
        if (default, low, high) != expected:
            wrong.append(f"{name}: docs {default, low, high}, code {expected}")
    assert not wrong, f"settings table disagrees with the code: {wrong}"


#: The clip score as the docs write it out with numbers.
FORMULA = re.compile(
    r"q\s*=\s*([0-9.]+)\s*x\s*4\s*x\s*\(\s*25\s*-\s*MetricX[^)]*\)\s*\+\s*([0-9.]+)\s*x\s*chrF"
)


def test_the_clip_score_formula_matches_the_weights():
    """The formula is written out in several documents. All must agree with the
    constants, and chrF's weight is whatever MetricX leaves."""
    written = set(FORMULA.findall(corpus()))
    assert written, "no document writes out the clip score with its weights"
    expected = (as_number(f"{C.SCORE_W_METRICX}"), as_number(f"{C.SCORE_W_CHRF}"))
    found = {(as_number(m), as_number(c)) for m, c in written}
    assert found == {expected}, f"docs write the clip score as {sorted(found)}, code uses {expected}"
    assert round(C.SCORE_W_METRICX + C.SCORE_W_CHRF, 12) == 1.0, (
        "the docs say chrF gets 1 minus the MetricX weight; the constants disagree"
    )
    assert quoted_defaults().get("score_weight_metricx") == {C.SCORE_W_METRICX}


def test_burn_uid_is_quoted_exactly():
    """Where the weight goes when nobody wins is a published guarantee."""
    quoted = quoted_defaults().get("burn_uid", set())
    assert quoted == {float(C.BURN_UID)}, (
        f"docs quote burn_uid {sorted(quoted)}, the code's default is {C.BURN_UID}"
    )
    assert "`burn_uid`" in text(ROOT / "README.md"), "the README never names burn_uid"


def test_the_round_has_the_documented_number_of_clips():
    """Every count of a round's clips in the pages people follow is the same one."""
    count = re.compile(r"\b(\d[\d,]*)[ -]clips?\b")
    found = {}
    for path, number, line in lines(OPERATIONAL + [ROOT / "docs" / "design.md"]):
        for value in count.findall(line):
            found.setdefault(int(as_number(value)), []).append(where(path, number))
    assert CLIPS_PER_ROUND in found, "no document states how many clips a round has"
    others = {n: places for n, places in found.items() if n != CLIPS_PER_ROUND}
    assert not others, f"docs give other clip counts: {others}"
    for page in (ROOT / "README.md", ROOT / "docs" / "protocol.md", ROOT / "docs" / "miner.md"):
        assert re.search(rf"\b{CLIPS_PER_ROUND} clips\b", text(page)), (
            f"{page.relative_to(ROOT)} does not say a round is {CLIPS_PER_ROUND} clips"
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


def test_the_decimals_and_frame_limits_are_stated():
    """These decide what two validators compare and what a long clip loses."""
    namespace = _constant_namespace()
    for name in ("FPS", "MAX_FRAMES", "ROUND_SECONDS"):
        assert re.search(rf"`{name}`\s*(?:\(|is\s)\s*{namespace[name]}\b", corpus()), (
            f"no document states {name} with its value ({namespace[name]})"
        )
    quoted = quoted_defaults()
    for name in ("clip_metric_decimals", "model_score_decimals"):
        assert name in quoted, f"no document states the default of {name}"


def test_chrf_parameters_are_the_pinned_ones():
    from signet.evaluation import scores

    quoted = quoted_defaults()
    for name, value in (("chrf_char_order", scores.CHRF_CHAR_ORDER),
                        ("chrf_word_order", scores.CHRF_WORD_ORDER),
                        ("chrf_beta", scores.CHRF_BETA)):
        assert quoted.get(name) == {float(value)}, (
            f"docs give {name} defaults {sorted(quoted.get(name, ()))}, the code's is {value}"
        )


def test_the_metricx_checkpoint_is_the_pinned_one():
    named = set(re.findall(r"google/metricx-[a-z0-9.-]+[a-z0-9]", corpus()))
    assert named == {C.METRICX_CHECKPOINT}, (
        f"docs name MetricX checkpoints {sorted(named)}, code uses {C.METRICX_CHECKPOINT}"
    )


# ---------------------------------------------------------------------------
# Status, versions and the architecture
# ---------------------------------------------------------------------------

def test_the_documented_pin_status_is_the_real_one():
    """MetricX's pins are a setting. While its default is empty, the validator
    docs must say that nobody scores until the owner sets it, since it decides
    whether a validator starts."""
    validator = text(ROOT / "docs" / "validator.md")
    assert "`metricx_files_sha256`" in validator, "docs/validator.md never names the pin setting"
    claim = "No validator can score a round until the\n  owner sets it."
    if C.METRICX_FILES_SHA256:
        assert claim not in validator, "MetricX has a default pin, but the docs say it has none"
    else:
        assert claim in validator, "the pin default is empty and docs/validator.md does not say so"


def test_the_spec_version_is_the_current_one():
    from signet import __spec_version__

    quoted = {int(v) for v in re.findall(r"__spec_version__[^\n]{0,80}?currently\s+(\d+)", corpus())}
    assert quoted, "no document states the current spec version"
    assert quoted == {__spec_version__}, (
        f"docs give spec version {sorted(quoted)}, the code's is {__spec_version__}"
    )


def test_the_architecture_the_docs_describe_is_published():
    from signet.submission.architecture import published_specs

    specs = published_specs()
    named = set(re.findall(r"\bsignet-[a-z0-9-]+-v\d+\b", corpus()))
    assert named, "no document names an architecture id"
    assert named <= set(specs), f"docs name architectures with no published spec: {sorted(named - set(specs))}"

    counts = re.findall(r"\b(\d{1,3}(?:,\d{3}){2,})\s+parameters(?:\s+in\s+(\d+)\s+stored\s+tensors)?",
                        corpus())
    assert counts, "no document states the architecture's parameter count"
    for spec_id in named:
        spec = specs[spec_id]
        for parameters, tensors in counts:
            assert as_number(parameters) == spec.parameters, (
                f"docs give {parameters} parameters, {spec_id} has {spec.parameters:,}"
            )
            if tensors:
                assert int(tensors) == len(spec.tensors), (
                    f"docs give {tensors} tensors, {spec_id} has {len(spec.tensors)}"
                )
        assert spec.sha256 in text(ROOT / "docs" / "protocol.md"), (
            f"docs/protocol.md does not give {spec_id}'s spec SHA-256"
        )


def test_every_record_format_the_docs_name_exists():
    """`signet-settings/2`, `signet-eval-release/1` and the rest are what a
    validator checks a signed document against. A stale one sends a reader
    looking for a format nothing writes."""
    code = "\n".join(text(path) for path in CODE_DOCSTRINGS)
    named = set(re.findall(r"\b((?:signet-[a-z-]+|btauth)/\d+)\b", corpus()))
    assert named, "no document names a record format"
    missing = sorted(fmt for fmt in named if fmt not in code)
    assert not missing, f"docs name formats the code does not use: {missing}"


# ---------------------------------------------------------------------------
# Mechanisms that are gone
# ---------------------------------------------------------------------------

#: Each removed mechanism, by the words that only it used. History belongs in
#: CHANGELOG.md, which these checks skip.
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
    "provisioning": r"signet validator (?:provision|rehearse|corpus)|provision_runtime",
    "audit bundles": r"\bsignet audit\b|audit bundle|verify_audit_bundle",
    "local evaluation": r"\bsignet miner (?:eval|commit|publish)\b|local_eval\.py",
    "the corpus pool": r"signet owner pool|pool_from_public_corpora|build_corpus_index",
    "the sandbox": r"\bbwrap\b|bubblewrap",
    "Merkle proofs": r"\bmerkle\b",
    "the VRAM budget": r"VRAM budget|SUBMISSION_VRAM_GIB",
    "the compute budget": r"compute per second of video|load allowance|WALLCLOCK_BUDGET_RATIO",
    "the private corpus": r"held-out (?:corpus|set|references?|run)|private corpus",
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


def test_bleurt_is_not_part_of_the_score_anywhere():
    """BLEURT left the score. docs/design.md may still cite published BLEURT
    results to compare with the field; nothing may score with it."""
    design = ROOT / "docs" / "design.md"
    anywhere = re.compile(r"BLEURT", re.IGNORECASE)
    offenders = [where(path, number) for path, number, line in lines()
                 if path != design and anywhere.search(line)]
    assert not offenders, f"BLEURT is named outside the design document: {offenders}"

    as_score = re.compile(
        r"[0-9.]+\s*x\s*BLEURT|BLEURT_(?:norm|canary|main)|BLEURT-20|BLEURT carries"
        r"|BLEURT (?:is|stays) (?:in|part of) the score",
        re.IGNORECASE,
    )
    offenders = [where(design, number) for _path, number, line in lines([design])
                 if as_score.search(line)]
    assert not offenders, f"docs/design.md still scores with BLEURT: {offenders}"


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
