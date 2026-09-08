"""What produced a score, recorded alongside the score itself.

Two validators are supposed to agree. Whether they actually do depends on
things a round record does not otherwise mention: which sacrebleu computed the
chrF, which Unicode tables segmented the characters, which BLEURT checkpoint ran
and on what hardware. A record that omits them cannot be re-derived with
confidence months later, and a disagreement between two validators cannot be
told apart from a disagreement between two library versions.

So every record carries this fingerprint, and the fields are chosen for what can
actually change a number:

* **sacrebleu** owns BLEU and chrF end to end. A minor release that alters
  tokenisation moves every score in the round.
* **Unicode data** decides what a character is, which chrF counts.
* **The metrics source itself** is hashed: settings live in that file, and a
  local edit is exactly the kind of drift this is meant to expose.
* **torch, CUDA and the device** matter only for BLEURT, which is a neural
  network — the one metric here that is not exact arithmetic. Its reproducibility
  is bounded rather than absolute; see ``docs/scoring.md``.

Nothing here is consensus. It is evidence about consensus.
"""

from __future__ import annotations

import hashlib
import platform
import unicodedata
from pathlib import Path
from typing import Any


def _version(distribution: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(distribution)
    except PackageNotFoundError:
        return "absent"


def _source_digest(*modules: str) -> str:
    """SHA-256 over the scoring sources, in a fixed order.

    Catches the case no version string can: a validator running edited metric
    code that still reports the same package versions.
    """
    digest = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for name in modules:
        path = here / name
        digest.update(name.encode())
        digest.update(path.read_bytes() if path.is_file() else b"")
    return digest.hexdigest()


def _torch_state() -> dict[str, Any]:
    """Torch, CUDA and device — BLEURT's reproducibility surface."""
    try:
        import torch
    except ImportError:
        return {"torch": "absent"}

    state: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda": torch.version.cuda or "none",
    }
    if torch.cuda.is_available():  # pragma: no cover - depends on the host
        state["device"] = torch.cuda.get_device_name(0)
    return state


def scoring_environment(with_bleurt: bool = True) -> dict[str, Any]:
    """Everything that can change a number in this round's scores."""
    environment: dict[str, Any] = {
        "schema": "signet-scoring-environment/1",
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "unicode": unicodedata.unidata_version,
        "sacrebleu": _version("sacrebleu"),
        "scoring_source_sha256": _source_digest(
            "metrics.py", "grounding.py", "aggregate.py", "duplicates.py"
        ),
        "bleurt": None,
    }
    if with_bleurt:
        environment["bleurt"] = {
            "checkpoint": "lucadiliello/BLEURT-20",
            "bleurt_pytorch": _version("bleurt-pytorch"),
            "transformers": _version("transformers"),
            **_torch_state(),
        }
    return environment
