"""The documentation must quote the constants the code actually uses.

Every number in `docs/` and `README.md` is a rule a miner reads before spending
a week of compute, or a validator reads before trusting a score. Prose drifts
from code silently: nothing fails, the tests stay green, and the first person
to notice is someone who was rejected for a threshold the docs never mentioned.

So the thresholds are asserted here rather than reviewed by eye. A constant
change that leaves the docs behind fails CI with the file that still disagrees.
"""

from __future__ import annotations

import re
from pathlib import Path

from signet.common import constants as C

ROOT = Path(__file__).resolve().parents[2]

#: CHANGELOG.md is excluded on purpose and is the only exclusion: it records what
#: each release changed, so it names mechanisms that are gone by design. Every
#: other markdown file in the tree describes the subnet as it is now.
HISTORY = {"CHANGELOG.md"}

#: Everything, not just `docs/`. Scoped to `docs/` and the README, these checks
#: missed `runtime/README.md`, `THIRD_PARTY_NOTICES.md` and the reference model's
#: own README, which quote the same thresholds and describe the same mechanisms.
DOCS = sorted(
    path for path in ROOT.rglob("*.md")
    if path.name not in HISTORY
    and not any(part in {".venv", "node_modules", "state", ".git"} for part in path.parts)
)

#: Module and script docstrings are documentation too, and are read by whoever is
#: about to run the thing. `scripts/rehearse_round.py` described itself as pulling
#: a container image for three specs after the container was removed, because
#: nothing checked prose outside `*.md`.
CODE_DOCSTRINGS = sorted(
    path for path in [*(ROOT / "scripts").rglob("*.py"),
                      *(ROOT / "signet").rglob("*.py"),
                      *(ROOT / "neurons").rglob("*.py")]
    if "__pycache__" not in path.parts
)


def corpus() -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in DOCS)


def numbers_after(pattern: str) -> list[str]:
    """Every number the docs write in a given phrase.

    The phrase is the load-bearing part: searching for a bare "1.25" would be
    satisfied by any 1.25 anywhere, which is how a stale threshold survives a
    test that looks like it checks one.
    """
    return re.findall(pattern, corpus())


def test_grounding_floor_is_the_one_the_gate_uses():
    """The floor decides who earns nothing; it cannot be approximately right."""
    quoted = set(
        numbers_after(r"G_canary\s*<\s*([0-9]+\.[0-9]+)")
        + numbers_after(r"(?:falls below|floor|below)\s+([0-9]+\.[0-9]+)\s*(?:on chrF|x|x\b)")
    )
    assert quoted, "no document states the grounding floor in a recognisable form"
    assert quoted == {f"{C.MIN_CANARY_GROUNDING_RATIO}"}, (
        f"docs quote grounding floors {sorted(quoted)}, "
        f"the gate uses {C.MIN_CANARY_GROUNDING_RATIO}"
    )


def test_composite_formula_matches_the_weights():
    """S_total is written out in several documents. All of them must agree."""
    written = numbers_after(
        r"S_total\s*=\s*([0-9.]+)\s*[x]\s*S_translation"
    )
    assert written, "no document writes out the composite"
    assert set(written) == {f"{C.W_TRANSLATION:.2f}"}, (
        f"docs write S_translation weights {sorted(set(written))}, code uses {C.W_TRANSLATION}"
    )
    for weight, term in ((C.W_GENERALIZATION, "S_generalization"),):
        quoted = set(numbers_after(rf"([0-9.]+)\s*[x]\s*{term}"))
        assert quoted == {f"{weight:.2f}"}, (
            f"docs write {term} weights {sorted(quoted)}, code uses {weight}"
        )


def test_translation_metric_weights_match():
    for weight, name in (
        (C.W_BLEURT, "BLEURT"),
        (C.W_CHRF, "chrF"),
        (C.W_BLEU, "BLEU"),
    ):
        quoted = set(numbers_after(rf"([0-9]\.[0-9]+)\s*[x]?\s*{name}_?n?o?r?m?\b"))
        assert f"{weight:.2f}" in quoted, (
            f"docs never write {name} at its weight {weight}; found {sorted(quoted)}"
        )


def test_the_vram_budget_is_quoted_exactly():
    """The budget replaced the parameter cap, and it is consensus-critical: a
    validator that provisions less rejects submissions others accept."""
    quoted = set(numbers_after(r"([0-9]+)\s*GiB"))
    assert quoted, "the VRAM budget is not stated in the docs"
    assert str(C.SUBMISSION_VRAM_GIB) in quoted, (
        f"docs quote VRAM figures {sorted(quoted)}, code budgets {C.SUBMISSION_VRAM_GIB} GiB"
    )


def test_no_document_still_advertises_a_parameter_cap():
    """A miner who reads that a 2B ceiling applies will not bring the base model
    the network is built around."""
    offenders = [
        f"{path.name}:{i}"
        for path in DOCS
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"parameter cap|2B parameters|R04|2 billion (?:total )?parameters"
                      r"|cap(?:ped)? at \d+ ?(?:B|billion)", line, re.I)
    ]
    assert not offenders, f"docs still describe a parameter cap: {offenders}"


def test_wallclock_budget_is_quoted_exactly():
    quoted = set(numbers_after(r"([0-9]+)\s*(?:s|seconds?) (?:of )?compute per second"))
    assert quoted, "the wall-clock budget is not stated in a recognisable form"
    assert quoted == {f"{C.WALLCLOCK_BUDGET_RATIO:.0f}"}, (
        f"docs quote budgets {sorted(quoted)}, code uses {C.WALLCLOCK_BUDGET_RATIO}"
    )


def test_slice_sizes_and_cooldown_match():
    text = corpus()
    for name, size in C.SLICE_SIZES.items():
        assert re.search(rf"\b{size}\b", text), f"slice {name} ({size}) missing from the docs"
    assert sum(C.SLICE_SIZES.values()) == C.CLIPS_PER_ROUND
    cooldown = set(numbers_after(r"([0-9]+)[- ]day"))
    assert cooldown == {str(C.CLIP_COOLDOWN_DAYS)}, (
        f"docs quote cooldowns {sorted(cooldown)}, code uses {C.CLIP_COOLDOWN_DAYS}"
    )


def test_emission_shares_match():
    quoted = set(numbers_after(r"([0-9]+)%\s*(?:of miner emissions|shared|to the top)"))
    for share in (C.QUALIFYING_POOL_SHARE, C.ARENA_SHARE):
        assert f"{int(share * 100)}" in quoted or f"{int(share * 100)}%" in corpus(), (
            f"emission share {share} is not documented"
        )


def test_arena_curve_percentages_match_the_decay():
    """The published curve must be the one exp(-decay x rank) produces."""
    from signet.scoring.emissions import arena_weights

    text = corpus()
    for rank, share in enumerate(arena_weights()[:3], start=1):
        percent = f"{share * 100:.1f}"
        assert percent in text, (
            f"rank {rank} pays {percent}% of the arena, which the docs do not say"
        )


def test_schema_and_spec_versions_are_documented():
    from signet import __spec_version__

    text = corpus()
    assert C.MANIFEST_SCHEMA_VERSION in text
    assert str(__spec_version__) in text


def test_no_document_still_describes_a_container_submission():
    """Spec 3 removed miner-built images. Prose that still promises one sends a
    miner to build something the network will not accept.

    Targets instructions, not the noun. Spec 6 removed the container from the
    validator side too, and explaining what replaced it (and what got weaker in
    the trade) requires naming the thing that is gone. A document that says an
    image digest used to cover the whole userland is doing its job; one that tells
    a miner to build an image is the bug.
    """
    stale = re.compile(
        r"(docker hub|dockerhub|miner'?s? container image|build (?:a|your) container"
        r"|push (?:a|your|the) image)",
        re.IGNORECASE,
    )
    offenders = [
        f"{path.name}:{i}"
        for path in DOCS
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if stale.search(line) and "do not build" not in line.lower()
    ]
    assert not offenders, f"stale container-submission language in {offenders}"


def test_no_document_tells_a_validator_to_pull_a_runtime_image():
    """Spec 6 replaced the image with a provisioned environment. An operator who
    follows prose that says `docker pull` gets no runtime and no explanation:

    and the constant they would be pulling by is a lock digest, which is not an
    image reference at all."""
    stale = re.compile(
        r"(docker (?:pull|run|build)|podman |pull the (?:runtime )?image"
        r"|container runtime \(`?docker`?\))",
        re.IGNORECASE,
    )
    offenders = [
        f"{path.name}:{i}"
        for path in DOCS
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if stale.search(line)
    ]
    assert not offenders, f"docs still send a validator to a container runtime: {offenders}"


def test_the_sandbox_is_documented_as_what_it_actually_is():
    """The isolation mechanism is a published guarantee (R07, and the claim that
    a submission cannot read the held-out references). If the docs describe a
    mechanism the code does not use, an operator cannot verify either one."""
    text = corpus()
    for token in ("bwrap", "unshare", "namespace"):
        assert token in text, (
            f"no document mentions {token!r}; a validator has to install and "
            "understand the sandbox, so it cannot go undocumented"
        )


def test_runtime_profile_names_are_real():
    """A profile named in the docs must be one the network actually offers."""
    text = corpus()
    quoted = set(re.findall(r"torch\d+\.\d+-transformers\d+\.\d+", text))
    unknown = quoted - set(C.RUNTIME_PROFILES)
    assert not unknown, f"docs name runtime profiles that do not exist: {sorted(unknown)}"


def test_metric_rounding_is_documented():
    """The rounding is now a published guarantee, so it has to be the real one."""
    text = corpus()
    assert "METRIC_DECIMALS" in text, "the metric rounding is not mentioned anywhere"
    quoted = set(numbers_after(r"METRIC_DECIMALS`?\s*=\s*([0-9]+)"))
    assert quoted == {str(C.METRIC_DECIMALS)}, (
        f"docs quote METRIC_DECIMALS {sorted(quoted)}, code uses {C.METRIC_DECIMALS}"
    )


def test_constraints_pin_everything_the_fingerprint_records():
    """A round record names the versions that decided its numbers. Whatever it
    names must be pinned, or the record documents drift instead of preventing it."""
    from signet.scoring.environment import scoring_environment

    constraints = (ROOT / "constraints.txt").read_text(encoding="utf-8")
    pinned = {
        line.split("==")[0].strip().lower().replace("_", "-")
        for line in constraints.splitlines()
        if "==" in line and not line.lstrip().startswith("#")
    }
    assert pinned, "constraints.txt pins nothing"

    environment = scoring_environment()
    recorded = {"sacrebleu"} | {
        key for key in environment["bleurt"] if key in {"transformers", "torch"}
    }
    recorded.add("bleurt-pytorch")

    missing = sorted(name for name in recorded if name not in pinned)
    assert not missing, f"the round record names {missing}, which constraints.txt leaves unpinned"


def _tracked_files() -> list[str]:
    import subprocess

    out = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return out.stdout.split()


def test_the_repository_ships_no_model_weights():
    """A clone gives a miner the mechanism and the contract, never a model.

    The trained models are the competitive artifact the subnet exists to
    produce. Shipping one would pay every miner to resubmit the same weights,
    and would hand away the owner's model to anyone who ran `git clone`.
    """
    weight_suffixes = (
        ".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".tflite", ".gguf", ".task",
    )
    shipped = [f for f in _tracked_files() if f.lower().endswith(weight_suffixes)]
    assert not shipped, f"model weights are tracked in this repository: {shipped}"


def test_gitignore_refuses_weights_anywhere_in_the_tree():
    """Not only absent, unable to be added by accident.

    `git add -A` after a training run is the realistic way a checkpoint gets
    published, so the guarantee has to be an ignore rule rather than a habit.
    """
    import subprocess

    for candidate in (
        "models/x.safetensors", "signet/x.pt", "reference_model/model.safetensors",
        "x.ckpt", "nested/deep/adapter.gguf",
    ):
        result = subprocess.run(
            ["git", "check-ignore", "-q", candidate], cwd=ROOT, capture_output=True
        )
        assert result.returncode == 0, f"a weight file at {candidate} would not be ignored"


def test_no_document_sends_a_miner_to_hugging_face_to_publish():
    """Submissions live in the subnet's store; the schema rejects any other
    provider. Prose that says otherwise sends a miner to build something that is
    rejected on arrival: which is what it did before this test existed.

    Hugging Face as a source of *base models* is fine and expected; this targets
    publishing a submission there.
    """
    offenders = []
    for path in DOCS + [ROOT / "reference_model" / "README.md"]:
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            low = line.lower()
            points_at_hf = bool(re.search(r"--manifest-uri\s+hf:", low))
            publishes_to_hf = "hugging face" in low and bool(
                re.search(r"\bpublish|\bupload", low)
            )
            if points_at_hf or publishes_to_hf:
                offenders.append(f"{path.name}:{i}")
    assert not offenders, f"docs tell a miner to publish a submission to Hugging Face: {offenders}"


def test_no_document_still_says_the_manifest_names_an_image():
    """Spec 3 made the runtime the network's. A manifest names a profile, never
    an image or a digest of one."""
    stale = re.compile(r"image\s*\+\s*\*{0,2}digest|image tag|your image digest", re.I)
    offenders = [
        f"{path.name}:{i}"
        for path in DOCS
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if stale.search(line)
    ]
    assert not offenders, f"docs still say the manifest names an image: {offenders}"


def test_the_load_allowance_is_documented():
    """It is part of the R08 rule. A miner sizing a checkpoint against the
    wall-clock budget needs to know loading is not charged against it."""
    quoted = set(numbers_after(r"([0-9]+)[- ]second(?:s)? (?:\(15 minute\) )?model load allowance"))
    quoted |= set(numbers_after(r"after a ([0-9]+) s load allowance"))
    assert quoted, "the model load allowance is not stated in the docs"
    assert quoted == {f"{C.MODEL_LOAD_ALLOWANCE_SECONDS:.0f}"}, (
        f"docs quote load allowances {sorted(quoted)}, "
        f"code uses {C.MODEL_LOAD_ALLOWANCE_SECONDS}"
    )


def test_the_qualifying_score_floor_is_documented():
    """It decides whether a miner is paid at all, so the number has to be public."""
    quoted = set(numbers_after(r"score floor of \*\*S_total >= ([0-9.]+)\*\*"))
    assert quoted, "the qualifying score floor is named but its value is never given"
    assert quoted == {f"{C.QUALIFYING_SCORE_FLOOR}"}, (
        f"docs quote score floors {sorted(quoted)}, code uses {C.QUALIFYING_SCORE_FLOOR}"
    )


def test_the_score_floor_is_documented_as_gating_both_phases():
    """`compute_emissions` filters by the floor once, before both the qualifying
    split and the arena. Documenting it as a qualifying-pool condition would tell
    a miner below the floor that they still place in the arena; they do not."""
    text = corpus()
    assert re.search(r"both\s+(?:emission\s+)?phases|gates both phases", text, re.I), (
        "the docs do not say the score floor gates the arena as well"
    )


def test_no_document_promises_to_publish_translations():
    """Records carry per-clip scores, not translated text. A translation of a
    held-out clip approximates its reference, and the clips rotate back into the
    pool: promising to publish them describes a corpus leak the code refuses."""
    offenders = [
        f"{path.name}:{i}"
        for path in DOCS
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"per-clip output|publish(?:es|ing)? .{0,30}translations", line, re.I)
    ]
    assert not offenders, f"docs promise to publish per-clip translations: {offenders}"


def test_no_document_still_scores_pose():
    """Pose was removed from the composite. Prose that still promises a pose
    component tells a miner to ship a keypoint estimator for a score that no
    longer exists: and to spend parameters from the cap doing it."""
    offenders = [
        f"{path.name}:{i}"
        for path in DOCS
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"S_pose|pose component|pose score|scored at 0\.15", line, re.I)
    ]
    assert not offenders, f"docs still describe a pose component: {offenders}"


def test_no_document_tells_anyone_to_run_a_bare_script():
    """There is one entry point. A doc that says `python scripts/x.py` sends a
    reader around the CLI to a path that only exists in a git checkout, which is
    not how anyone who pip-installed the package has it."""
    offenders = [
        f"{path.name}:{i}"
        for path in DOCS
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"python3?\s+(scripts|neurons)/\S+\.py", line)
    ]
    assert not offenders, f"docs invoke a script directly instead of the CLI: {offenders}"


def test_every_cli_command_the_docs_mention_exists():
    """A renamed subcommand that the docs still name is a command that fails in
    front of the person following the instructions."""
    from signet import cli

    known = {
        f"signet {group} {command.name}"
        for group, (_summary, commands) in cli.GROUPS.items()
        for command in commands
    }
    mentioned = set()
    for path in DOCS:
        mentioned.update(re.findall(r"signet (?:miner|validator|audit|owner) [a-z-]+",
                                    path.read_text(encoding="utf-8")))
    unknown = sorted(mentioned - known)
    assert not unknown, f"docs name commands the CLI does not offer: {unknown}"


# ---------------------------------------------------------------------------
# Prose inside the code
# ---------------------------------------------------------------------------

def test_no_module_describes_a_mechanism_the_subnet_removed():
    """A docstring is what the person about to run the thing reads.

    `scripts/rehearse_round.py` described itself as pulling a container image for
    three specs after the container was removed, and no check saw it, because
    every documentation check scanned `*.md` only.

    Explaining the history is allowed and wanted: `runtime_env.py` and
    `executor.py` both say what spec 5 did and why it changed, and a reader is
    better off for it. What is not allowed is present tense: prose that tells
    someone the code does something it no longer does.
    """
    removed = re.compile(
        r"(pull the (?:runtime )?image|pulls the image|docker (?:run|pull|build)"
        r"|the validator pulls it)",
        re.IGNORECASE,
    )
    past = re.compile(
        r"\b(through spec \d|spec \d\b|earlier|used to|was a|drops?|dropped|removed|no longer|"
        r"replaced|instead of)\b",
        re.IGNORECASE,
    )
    offenders = []
    for path in CODE_DOCSTRINGS:
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines, 1):
            if not removed.search(line):
                continue
            # Read the sentence, not the line: prose wraps, so the tense marker
            # that makes a mention historical is often on a neighbouring line.
            window = " ".join(lines[max(0, number - 3):number + 2])
            if not past.search(window):
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()}")
    assert not offenders, f"code prose still describes the container era: {offenders}"


def test_no_module_docstring_points_at_a_path_that_is_gone():
    """Docstrings cite files by path, and those paths rot silently: nothing
    imports a string."""
    referenced = re.compile(r"`((?:scripts|signet|neurons|runtime|docs|tests)/[\w./-]+?)`")
    offenders = []
    for path in CODE_DOCSTRINGS:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for target in referenced.findall(line):
                clean = target.rstrip(".")
                if "*" in clean or clean.endswith("/"):
                    continue
                if not (ROOT / clean).exists():
                    offenders.append(f"{path.relative_to(ROOT)}:{number}: {clean}")
    assert not offenders, f"code prose cites paths that do not exist: {offenders}"


def test_the_documented_incident_categories_are_the_real_ones():
    """A runbook that names a category the code cannot emit sends the reader
    looking for a record that never gets written."""
    from signet.audit import incident

    text = (ROOT / "docs" / "validator.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"^\| `([a-z]+)` \|", text, re.M))
    assert documented, "no category table found in docs/validator.md"
    assert documented == incident.CATEGORIES, (
        f"documented but not real: {sorted(documented - incident.CATEGORIES)}; "
        f"real but undocumented: {sorted(incident.CATEGORIES - documented)}"
    )


def test_every_extra_the_docs_tell_you_to_install_exists():
    """`pip install -e ".[r2]"` on a name pyproject does not define fails with a
    warning rather than an error, so the reader gets a working install that is
    missing exactly the dependency the page was about to use."""
    import tomllib

    with open(ROOT / "pyproject.toml", "rb") as handle:
        defined = set(tomllib.load(handle)["project"]["optional-dependencies"])

    documented = set()
    for path in DOCS:
        for group in re.findall(r'pip install[^\n]*\[([a-z0-9,\s]+)\]', path.read_text(encoding="utf-8")):
            documented.update(name.strip() for name in group.split(",") if name.strip())

    assert documented, "no extras found in the docs; the check would be vacuous"
    assert documented <= defined, (
        f"the docs install extras pyproject does not define: {sorted(documented - defined)}"
    )
