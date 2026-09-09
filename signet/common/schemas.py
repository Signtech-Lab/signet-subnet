"""Wire and record schemas.

Three kinds of object cross a trust boundary in this subnet and therefore need a
schema rather than a dict:

* the **manifest** a miner commits, which a validator parses from an untrusted
  source and must reject cleanly rather than crash on;
* the **prediction** the sandbox writes, one line of JSONL per clip, parsed from
  the output of code the validator did not write;
* the **scoring record** a validator publishes, which anyone must be able to
  re-derive from the same inputs months later.

Validation here is deliberately strict and total. A malformed submission is a
rejection with a published cause (Appendix B), never an exception that halts a
round — so every parser in this module raises exactly one exception type that
the caller maps to a rejection code.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from signet.common import constants as C

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HF_REVISION_RE = re.compile(r"^[0-9a-f]{7,40}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


class SchemaError(ValueError):
    """A document did not conform. Carries the rejection code to publish."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _require(obj: Any, key: str, kind: type, code: str) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        raise SchemaError(code, f"missing field {key!r}")
    value = obj[key]
    if not isinstance(value, kind):
        raise SchemaError(
            code, f"field {key!r} must be {kind.__name__}, got {type(value).__name__}"
        )
    return value


# ---------------------------------------------------------------------------
# Submission manifest
# ---------------------------------------------------------------------------


#: An R2 key prefix and revision: path-safe, no traversal, no leading slash.
_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*(?:/[A-Za-z0-9][A-Za-z0-9._\-]*)*$")

_ENTRY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class ModelRef:
    """The submission itself: where the model lives and how to load it.

    One repository holds the weights and the code that loads them, pinned to a
    commit so neither can be swapped after scoring. Nothing executable is
    submitted — the validator supplies the environment, named by ``runtime``.
    """

    #: Always ``constants.SUBMISSION_PROVIDER``. Kept in the manifest, and in
    #: the digest, so a submission says where it expects to be read from.
    provider: str
    #: Key prefix inside the bucket — the miner's own space.
    repo: str
    #: One immutable submission under that prefix.
    revision: str
    files_sha256: dict[str, str]
    entry: str
    runtime: str

    @property
    def base_url(self) -> str:
        """Where this submission's files are read from."""
        return f"{C.SUBMISSION_BASE_URL}/{self.repo}/{self.revision}"

    @staticmethod
    def parse(obj: Any) -> ModelRef:
        provider = _require(obj, "provider", str, "R02")
        if provider != C.SUBMISSION_PROVIDER:
            raise SchemaError(
                "R02",
                f"unsupported model provider {provider!r}; submissions live in "
                f"{C.SUBMISSION_PROVIDER!r}",
            )

        # Prefix and revision are joined into an object key and onto a URL, so
        # both must be path-safe. Immutability comes from files_sha256, which
        # the commitment pins: re-writing a published revision changes the
        # bytes and fails R01 rather than passing unnoticed.
        repo = _require(obj, "repo", str, "R02")
        if not _PREFIX_RE.match(repo) or ".." in repo.split("/"):
            raise SchemaError("R02", f"malformed key prefix {repo!r}")

        revision = _require(obj, "revision", str, "R02")
        if not _PREFIX_RE.match(revision) or "/" in revision:
            raise SchemaError("R02", f"malformed revision {revision!r}")

        files = _require(obj, "files_sha256", dict, "R01")
        if not files:
            raise SchemaError("R01", "files_sha256 must declare at least one file")
        for name, digest in files.items():
            if not isinstance(name, str) or not isinstance(digest, str):
                raise SchemaError("R01", "files_sha256 entries must be str -> str")
            if not _SHA256_RE.match(digest):
                raise SchemaError("R01", f"malformed sha256 for {name!r}")
            # The name is joined onto the cache directory before it is hashed
            # and mounted, so it must stay inside it.
            if name.startswith("/") or ".." in name.split("/") or "\\" in name:
                raise SchemaError(
                    "R01", f"file path must be relative and contain no '..': {name!r}"
                )

        # The entry point is code the validator imports, so it is declared and
        # hashed like everything else: the module it names must be one of the
        # declared files.
        entry = obj.get("entry", C.MODEL_ENTRY_DEFAULT)
        if not isinstance(entry, str) or not _ENTRY_RE.match(entry):
            raise SchemaError("R03", f"entry must be 'module:Class', got {entry!r}")
        module_file = entry.split(":", 1)[0].replace(".", "/") + ".py"
        if module_file not in files:
            raise SchemaError(
                "R03",
                f"entry module {module_file!r} is not among the declared files",
            )

        runtime = obj.get("runtime", C.DEFAULT_RUNTIME)
        if not isinstance(runtime, str) or runtime not in C.RUNTIME_PROFILES:
            raise SchemaError(
                "R03",
                f"unknown runtime {runtime!r}; this network offers "
                f"{sorted(C.RUNTIME_PROFILES)}",
            )

        return ModelRef(provider, repo, revision, dict(files), entry, runtime)


@dataclass(frozen=True)
class ModelDecl:
    """What the miner says the model is. Verified against the loaded model."""

    total_parameters: int
    trainable_parameters: int
    architecture_family: str
    base_model_provenance: str
    precision: str

    @staticmethod
    def parse(obj: Any) -> ModelDecl:
        total = _require(obj, "total_parameters", int, "R05")
        trainable = _require(obj, "trainable_parameters", int, "R05")
        if total <= 0:
            raise SchemaError("R05", "total_parameters must be positive")
        if trainable < 0 or trainable > total:
            raise SchemaError("R05", "trainable_parameters must be in [0, total]")
        # Declared over the cap is a rejection on its face; the validator still
        # re-counts by traversal, but there is no reason to pull the weights.
        return ModelDecl(
            total_parameters=total,
            trainable_parameters=trainable,
            architecture_family=_require(obj, "architecture_family", str, "R05"),
            base_model_provenance=_require(obj, "base_model_provenance", str, "R05"),
            precision=_require(obj, "precision", str, "R05"),
        )


@dataclass(frozen=True)
class Manifest:
    """A complete submission descriptor."""

    schema_version: str
    hotkey: str
    model: ModelRef
    declaration: ModelDecl
    declared_seed: int

    @staticmethod
    def parse(obj: Any) -> Manifest:
        version = _require(obj, "schema_version", str, "R09")
        if version != C.MANIFEST_SCHEMA_VERSION:
            raise SchemaError(
                "R09",
                f"schema_version {version!r}, this network runs "
                f"{C.MANIFEST_SCHEMA_VERSION!r}",
            )
        seed = _require(obj, "declared_seed", int, "R06")
        if not 0 <= seed < 2**32:
            raise SchemaError("R06", f"declared_seed out of range: {seed}")

        return Manifest(
            schema_version=version,
            hotkey=_require(obj, "hotkey", str, "R09"),
            model=ModelRef.parse(_require(obj, "model", dict, "R02")),
            declaration=ModelDecl.parse(_require(obj, "declaration", dict, "R05")),
            declared_seed=seed,
        )

    @staticmethod
    def from_json(raw: str | bytes) -> Manifest:
        try:
            obj = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SchemaError("R09", f"manifest is not valid JSON: {exc}") from exc
        return Manifest.parse(obj)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hotkey": self.hotkey,
            "model": {
                "provider": self.model.provider,
                "repo": self.model.repo,
                "revision": self.model.revision,
                "files_sha256": dict(self.model.files_sha256),
                # Both are hashed into the commitment: the entry point is code
                # the validator imports, and the runtime decides what that code
                # runs in. Either could otherwise be swapped after the freeze.
                "entry": self.model.entry,
                "runtime": self.model.runtime,
            },
            "declaration": {
                "total_parameters": self.declaration.total_parameters,
                "trainable_parameters": self.declaration.trainable_parameters,
                "architecture_family": self.declaration.architecture_family,
                "base_model_provenance": self.declaration.base_model_provenance,
                "precision": self.declaration.precision,
            },
            "declared_seed": self.declared_seed,
        }


# ---------------------------------------------------------------------------
# Container output
# ---------------------------------------------------------------------------


@dataclass
class ClipPrediction:
    """One line of the sandbox's JSONL output.

    A submission is a model that turns sign video into English, so a prediction
    is a clip id and a sentence. Nothing else is read back: a model that uses
    keypoints internally is free to, but the validator neither receives them nor
    scores them.
    """

    clip_id: str
    translation: str

    @staticmethod
    def parse_line(line: str) -> ClipPrediction:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SchemaError("R09", f"output line is not valid JSON: {exc}") from exc
        if not isinstance(obj, dict):
            raise SchemaError("R09", "output line must be a JSON object")

        clip_id = _require(obj, "clip_id", str, "R10")
        translation = _require(obj, "translation", str, "R10")
        return ClipPrediction(clip_id=clip_id, translation=translation)


# ---------------------------------------------------------------------------
# Scoring records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateVerdict:
    """One pass/fail decision, with the code to publish if it failed."""

    name: str
    passed: bool
    code: str | None = None
    detail: str = ""


@dataclass
class SliceScores:
    """Metric values over one slice of the held-out set."""

    slice_name: str
    n_clips: int
    bleu: float
    chrf: float
    bleurt: float
    #: Same metrics recomputed against a derangement of the references. The
    #: language-prior floor; see signet.scoring.grounding.
    bleu_deranged: float = 0.0
    chrf_deranged: float = 0.0
    bleurt_deranged: float = 0.0


@dataclass
class SubmissionScore:
    """Everything a validator publishes about one submission in one round."""

    hotkey: str
    rejected: bool = False
    rejection_code: str | None = None
    rejection_detail: str = ""
    gates: list[GateVerdict] = field(default_factory=list)
    slices: dict[str, SliceScores] = field(default_factory=dict)

    s_translation: float = 0.0
    s_generalization: float = 0.0
    s_total: float = 0.0

    grounding_ratio_canary: float = 0.0
    grounding_ratio_main: float = 0.0
    compute_seconds: float = 0.0
    video_seconds: float = 0.0
    #: Parameters counted by traversal inside the artifact; None when the
    #: submission was rejected before that stage.
    counted_parameters: int | None = None
    #: Per-clip translation quality on the main slices, keyed by clip id — the
    #: input to the paired bootstrap that decides leadership, published so a
    #: leadership decision can be replayed.
    per_clip: dict[str, float] = field(default_factory=dict)
    #: SHA-256 over this submission's translations for the round. Two identical
    #: models produce the same digest whatever their weights hash to, which is
    #: what the duplicate check compares. Published so the collapse is auditable.
    output_digest: str = ""


    def to_dict(self) -> dict[str, Any]:
        return {
            "hotkey": self.hotkey,
            "output_digest": self.output_digest,
            "rejected": self.rejected,
            "rejection_code": self.rejection_code,
            "rejection_detail": self.rejection_detail,
            "gates": [
                {"name": g.name, "passed": g.passed, "code": g.code, "detail": g.detail}
                for g in self.gates
            ],
            "slices": {
                name: {
                    "n_clips": s.n_clips,
                    "bleu": s.bleu,
                    "chrf": s.chrf,
                    "bleurt": s.bleurt,
                    "bleu_deranged": s.bleu_deranged,
                    "chrf_deranged": s.chrf_deranged,
                    "bleurt_deranged": s.bleurt_deranged,
                }
                for name, s in self.slices.items()
            },
            "s_translation": self.s_translation,
            "s_generalization": self.s_generalization,
            "s_total": self.s_total,
            "grounding_ratio_canary": self.grounding_ratio_canary,
            "grounding_ratio_main": self.grounding_ratio_main,
            "compute_seconds": self.compute_seconds,
            "video_seconds": self.video_seconds,
            "counted_parameters": self.counted_parameters,
            "per_clip": dict(self.per_clip),
        }
