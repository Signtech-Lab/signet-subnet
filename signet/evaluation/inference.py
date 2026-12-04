"""Running one model on the round's clips, inside the time limit.

The network, not the miner, supplies the code that runs a model: each
architecture has a runtime, registered in ``RUNTIMES``, that builds the model
from a weights file and translates one clip at a time. A runtime is ordinary
Python the network ships; what it must do:

* ``load(weights)`` builds the model, loads the file strictly and returns a
  ``Translator``. Inference should be reproducible: fp32, TF32 off,
  deterministic kernels (``signet.evaluation.metricx.deterministic_torch``),
  batch 1, greedy decoding.
* ``Translator.translate(clip, max_bytes=, deadline=)`` returns the English for
  one clip, stopping by ``max_bytes`` of output and by ``deadline`` (a
  ``time.monotonic()`` value), whichever comes first.
* ``Translator.close()`` frees the GPU.
* Optionally ``Runtime.prepare(clips, workdir)``: called once per round,
  untimed, before the first model. It does everything every model shares:
  start CUDA, and turn the round's clips into the architecture's input
  features (cached under ``workdir``), so no model pays for start-up or
  feature extraction inside its time limit. A failure here is this machine's
  (or the round data's), never a miner's.
* A problem with this machine rather than the model is raised as
  ``ValidatorFault``: the round is then abstained from rather than charged to
  the miner. The runner also treats as the machine's: running out of memory,
  CUDA/cuBLAS/cuDNN errors, operating-system errors, and a ``close()`` that
  fails (the GPU may not be clean for the next model). With the architecture
  fixed and the weights checked finite beforehand, whatever else is raised can
  only come from the weights, and is the model's failure.

The time limit (``EVAL_TIME_LIMIT_SECONDS``) covers loading plus every clip.
It is checked before and after each step; a runtime that honours ``deadline``
keeps the overrun to one decoding step. It is wall-clock time, so a model close
to the limit can finish on a fast validator and not on a slow one. The
runtime's decoder stops at the first token that is not a byte, so every step
adds a byte of output: the only slow model is one with long outputs, which the
too-long gate already scores 0.
"""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from signet.common import constants as C
from signet.evaluation.text import truncate_utf8

log = logging.getLogger(__name__)

#: Architecture id -> "module:attribute" of a zero-argument callable returning
#: its Runtime.
RUNTIMES: dict[str, str] = {
    "signet-shubert-byt5-v1": "signet.model.runtime:Runtime",
}

#: How a model's run ended.
OK = "ok"
TIMEOUT = "timeout"
LOAD_FAILED = "load_failed"
FAILED = "inference_error"


class ValidatorFault(RuntimeError):
    """A failure of this machine, not of the model. The round is abstained from."""


@dataclass(frozen=True)
class Clip:
    index: int
    path: Path
    duration_s: float


class Translator(Protocol):
    def translate(self, clip: Clip, *, max_bytes: int, deadline: float) -> str: ...

    def close(self) -> None: ...


class Runtime(Protocol):
    def load(self, weights: Path) -> Translator: ...

    # Optional: def prepare(self, clips: Sequence[Clip], workdir: Path) -> None


#: Text in an exception that says the machine failed, not the model.
_MACHINE_MARKERS = ("cuda error", "cublas", "cudnn", "nccl", "out of memory",
                    "device-side assert", "can't allocate memory", "nvml",
                    "deterministic implementation")


def machine_fault(exc: BaseException) -> bool:
    """Whether an exception from a runtime is this machine's failure."""
    if isinstance(exc, (ValidatorFault, MemoryError, OSError)):
        return True
    if "OutOfMemory" in type(exc).__name__:
        return True
    message = str(exc).lower()
    return any(marker in message for marker in _MACHINE_MARKERS)


class NoRuntime(RuntimeError):
    """This validator has no runtime for an architecture the round contains."""


def load_runtime(architecture: str, registry: dict[str, str] | None = None) -> Runtime:
    registry = RUNTIMES if registry is None else registry
    target = registry.get(architecture)
    if target is None:
        raise NoRuntime(f"no runtime for architecture {architecture!r}; upgrade signet")
    module, _, attribute = target.partition(":")
    factory = getattr(importlib.import_module(module), attribute)
    return factory()


@dataclass
class RunOutcome:
    status: str
    outputs: list[str] = field(default_factory=list)
    seconds: float = 0.0
    detail: str = ""


def run_model(runtime: Runtime, weights: Path, clips: Sequence[Clip], *,
              time_limit: float = C.EVAL_TIME_LIMIT_SECONDS,
              max_bytes: int = C.MAX_TRANSLATION_BYTES,
              clock: Callable[[], float] = time.monotonic) -> RunOutcome:
    """Load one model and translate every clip, or say why not."""
    started = clock()
    deadline = started + time_limit

    def outcome(status: str, outputs: list[str], detail: str = "") -> RunOutcome:
        return RunOutcome(status, outputs, round(clock() - started, 3), detail)

    try:
        translator = runtime.load(weights)
    except Exception as exc:  # noqa: BLE001 - classified below
        if machine_fault(exc):
            raise _as_fault(exc, "loading") from exc
        return outcome(LOAD_FAILED, [], f"{type(exc).__name__}: {exc}")
    outputs: list[str] = []
    try:
        if clock() > deadline:
            return outcome(TIMEOUT, outputs, f"loading took over {time_limit:g}s")
        for clip in clips:
            if clock() > deadline:
                return outcome(TIMEOUT, outputs, f"{len(outputs)} of {len(clips)} clips "
                               f"in {time_limit:g}s")
            try:
                text = translator.translate(clip, max_bytes=max_bytes, deadline=deadline)
            except Exception as exc:  # noqa: BLE001 - classified below
                if machine_fault(exc):
                    raise _as_fault(exc, f"clip {clip.index}") from exc
                return outcome(FAILED, outputs, f"clip {clip.index}: {type(exc).__name__}: {exc}")
            if not isinstance(text, str):
                return outcome(FAILED, outputs, f"clip {clip.index}: the runtime returned "
                               f"{type(text).__name__}, not text")
            if clock() > deadline:
                return outcome(TIMEOUT, outputs, f"{len(outputs)} of {len(clips)} clips "
                               f"in {time_limit:g}s")
            outputs.append(truncate_utf8(text, max_bytes))
        return outcome(OK, outputs)
    finally:
        # A close that fails may leave the GPU holding this model, and the next
        # model would then fail to load and be charged for it: abstain instead.
        try:
            translator.close()
        except Exception as exc:  # noqa: BLE001
            raise _as_fault(exc, "closing the model") from exc


def _as_fault(exc: BaseException, during: str) -> ValidatorFault:
    if isinstance(exc, ValidatorFault):
        return exc
    return ValidatorFault(f"{during}: {type(exc).__name__}: {exc}")
