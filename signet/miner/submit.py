"""Building and committing a submission.

A miner's on-chain footprint is one commitment. Everything else — weights, image,
manifest — lives off-chain at immutable, pinned locations. This module builds the
manifest from what the miner actually published, checks it against the same rules
the validator will apply, and produces the commitment payload.

Checking locally matters more here than it looks. A validator rejects a
malformed submission with a published code and the miner loses the round; the
same checks run here cost a second and cost nothing. Every function in this
module answers a question the validator will ask anyway.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from signet.common import constants as C
from signet.common.commitments import Commitment
from signet.common.hashing import manifest_digest, sha256_file
from signet.common.schemas import Manifest, SchemaError


@dataclass
class SubmissionPlan:
    """Everything needed to build a manifest, before it is assembled."""

    hotkey: str
    repo: str
    revision: str
    model_dir: Path
    files: list[str]
    total_parameters: int
    trainable_parameters: int
    architecture_family: str
    base_model_provenance: str
    #: ``<module>:<class>`` inside the repository. The module must be one of
    #: ``files``, so the code the validator imports is hashed like the weights.
    entry: str = C.MODEL_ENTRY_DEFAULT
    runtime: str = C.DEFAULT_RUNTIME
    precision: str = "bf16"
    declared_seed: int = 42
    #: Where the weights live. Submissions are served from the subnet's own
    #: store, and the schema rejects anything else, so this is not a choice
    #: the plan offers — it tracks the constant rather than restating it.
    provider: str = C.SUBMISSION_PROVIDER


def build_manifest(plan: SubmissionPlan) -> Manifest:
    """Assemble a manifest, hashing the declared files from disk."""
    files: dict[str, str] = {}
    for name in sorted(plan.files):
        path = Path(plan.model_dir) / name
        if not path.is_file():
            raise FileNotFoundError(
                f"declared file {name!r} not found under {plan.model_dir}"
            )
        files[name] = sha256_file(path)

    return Manifest.parse(
        {
            "schema_version": C.MANIFEST_SCHEMA_VERSION,
            "hotkey": plan.hotkey,
            "model": {
                "provider": plan.provider,
                "repo": plan.repo,
                "revision": plan.revision,
                "files_sha256": files,
                "entry": plan.entry,
                "runtime": plan.runtime,
            },
            "declaration": {
                "total_parameters": plan.total_parameters,
                "trainable_parameters": plan.trainable_parameters,
                "architecture_family": plan.architecture_family,
                "base_model_provenance": plan.base_model_provenance,
                "precision": plan.precision,
            },
            "declared_seed": plan.declared_seed,
        }
    )


def build_commitment(manifest: Manifest, manifest_uri: str) -> Commitment:
    """The payload to write on-chain.

    The digest binds the manifest bytes. Moving or editing the document at
    ``manifest_uri`` after committing invalidates the submission, which is the
    point of committing a digest rather than a location.
    """
    return Commitment(digest=manifest_digest(manifest), uri=manifest_uri)


def preflight(manifest: Manifest) -> list[str]:
    """Problems a validator would reject this submission for.

    Returns an empty list when the submission is well-formed as far as can be
    determined without executing it. It cannot check determinism, wall-clock or
    grounding — those need the container and the private clips — so an empty
    result means "correctly formed", not "will score well".
    """
    problems: list[str] = []


    if not manifest.model.files_sha256:
        problems.append("R01: no files declared")

    # A submission whose declared files omit the actual weights will pass hash
    # verification and then fail to load, which surfaces as an opaque container
    # crash. Cheap to catch here.
    names = set(manifest.model.files_sha256)
    if not any(n.endswith((".safetensors", ".bin", ".pt", ".pth", ".ckpt")) for n in names):
        problems.append(
            "R01: no weight-bearing file among declared files "
            f"({', '.join(sorted(names)[:4])}); the validator hashes only what is declared"
        )

    try:
        Commitment(
            digest=manifest_digest(manifest),
            uri=f"{C.SUBMISSION_BASE_URL}/placeholder/manifest.json",
        ).encode()
    except (ValueError, TypeError) as exc:
        # Only the encoding itself is guarded here. Anything else is a bug in
        # this package, and reporting it as a manifest defect sends the miner
        # looking in the wrong place.
        problems.append(f"commitment would not encode: {exc}")

    return problems


def verify_local_manifest(path: str | Path) -> tuple[Manifest | None, list[str]]:
    """Parse and preflight a manifest file. Never raises."""
    try:
        manifest = Manifest.from_json(Path(path).read_text(encoding="utf-8"))
    except SchemaError as exc:
        return None, [f"{exc.code}: {exc.detail}"]
    except (OSError, UnicodeDecodeError) as exc:
        return None, [f"unreadable manifest: {exc}"]
    return manifest, preflight(manifest)
