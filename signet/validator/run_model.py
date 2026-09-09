"""The validator's own runner, executed inside the sandbox.

A submission is a model, not a program: the miner publishes weights and a class
that loads them, and this file (which the miner never sees and cannot change)
is what actually runs. The validator mounts it read-only into a runtime image it
built itself, so every submission in every round is driven by identical code.

What it does, in the two modes a round needs:

``--mode count``      load the model and count what it loaded, by traversal,
                      to check it against the declaration. Nothing is
                      translated, and size is not a limit: the VRAM budget is.
``--mode translate``  load the model once, then hand it clip paths one at a
                      time and write one JSONL line per clip.

The model contract is one class with two methods::

    class Model:
        def __init__(self, model_dir: str, seed: int, device: str): ...
        def load(self) -> None: ...
        def translate(self, video_path: str) -> str | dict

``translate`` returns the English: a string, or a dict carrying
``translation``. Nothing else is read. A model that works internally on
keypoints is free to (several competitive architectures do) but the validator
neither receives them nor scores them.

A clip that raises is recorded with an empty translation and the reason, not
allowed to kill the run: one bad clip must cost its own score, not all 300.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import random
import sys
import time
import traceback
import zipfile
from pathlib import Path

# Imported here, before any submission code runs, so a model shipping a file
# named after one of them cannot be imported in its place later.
try:  # pragma: no cover - the runtime always has these
    import numpy  # noqa: F401
    import torch  # noqa: F401
except ImportError:
    # Deliberately not fatal *here*. An uncaught ImportError at module scope
    # leaves the sandbox with a bare traceback and no RUNTIME_FAULT marker, so
    # the validator would read a broken runtime as a failed submission and
    # reject the miner for it. Every path that needs these raises the marked
    # fault instead: cap_vram, seed_everything and torch_parameters.
    pass
try:  # pragma: no cover - optional in some runtimes
    import onnx  # noqa: F401
except ImportError:
    onnx = None

#: Model file types torch traversal cannot see. ONNX initializers are read
#: exactly when the ``onnx`` package is present and estimated at float32
#: otherwise; TFLite bundles are published in float16.
_ONNX_BYTES_PER_PARAMETER = 4
_TFLITE_BYTES_PER_PARAMETER = 2


def cap_vram(budget_gib: float, expected_devices: int) -> str:
    """Limit what the submission may allocate, so every validator agrees.

    Without this the verdict depends on the validator's hardware: a model that
    loads on a big card and OOMs on a small one would be scored by one validator
    and rejected by another, and the subnet would disagree with itself about the
    same submission. The budget is a protocol constant, so the process sees the
    same ceiling everywhere regardless of the card underneath.

    Every failure here raises rather than returning a note, and that is the point
    of this version. The previous one read ``get_device_properties(0)``, capped
    device 0 only, and returned ``"budget 80 GiB >= device 47 GiB; no cap
    applied"`` when the budget exceeded the card: so on a four-card host a
    submission was handed 189 GiB against a declared 80, and on an 80 GiB card it
    was handed exactly 80. Measured, not theorised: with the budget set to 1 GiB,
    ``cuda:0`` refused a 2 GiB allocation and ``cuda:1``, ``cuda:2`` and
    ``cuda:3`` each allowed it.

    That is the exact consensus split the budget exists to prevent, and it
    announced itself in a string nobody reads. A validator that cannot enforce
    the budget must abstain, not score.
    """
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{RUNTIME_FAULT}: no CUDA device, so the {budget_gib:.0f} GiB budget "
            "cannot be enforced. Scoring on CPU would exceed the wall-clock budget "
            "for every submission and charge the miners for this host's hardware"
        )

    count = torch.cuda.device_count()
    if count != expected_devices:
        raise RuntimeError(
            f"{RUNTIME_FAULT}: the sandbox exposes {count} GPU(s), but the protocol "
            f"gives a submission {expected_devices}. A different number is a "
            "different allocation, so this host would not be scoring what the rest "
            "of the network scores"
        )

    reports = []
    for index in range(count):
        total = torch.cuda.get_device_properties(index).total_memory / (1024 ** 3)
        if budget_gib > total:
            raise RuntimeError(
                f"{RUNTIME_FAULT}: cuda:{index} has {total:.0f} GiB but the budget is "
                f"{budget_gib:.0f} GiB, so the budget cannot be enforced on it. A "
                "validator whose cards are smaller than the budget gives every "
                "submission less than the network promised; see min_compute.yml"
            )
        # Size is not availability. A card big enough for the budget still cannot
        # deliver it while another process holds part of it, and the submission
        # would then OOM part-way through its own load(): which this validator
        # scores as R03, the miner shipping a model that does not load, for
        # memory the miner never had. Measured on a host running one other job:
        # a 47 GiB card with 7 GiB taken reports 40.0 GiB free against a 40 GiB
        # budget, so the very first submission to use what it was promised is
        # rejected for it.
        free = torch.cuda.mem_get_info(index)[0] / (1024 ** 3)
        if free < budget_gib:
            raise RuntimeError(
                f"{RUNTIME_FAULT}: cuda:{index} has {total:.0f} GiB but only "
                f"{free:.1f} GiB is free, and the budget is {budget_gib:.0f} GiB. "
                f"Something else on this host is holding {total - free:.1f} GiB. "
                "Scoring anyway would reject submissions for this validator's own "
                "co-tenants; the card a validator scores on is not shared"
            )
        torch.cuda.set_per_process_memory_fraction(budget_gib / total, index)
        reports.append(f"cuda:{index} {budget_gib:.0f}/{total:.0f} GiB")
    return "capped " + ", ".join(reports)


def seed_everything(seed: int) -> None:
    """Pin every RNG the loaded code might reach for.

    The determinism gate reruns a fixture at this seed and compares bytes, so
    anything stochastic that is not seeded here is a rejection the miner will
    struggle to reproduce.
    """
    random.seed(seed)
    # Not set here: it cannot be. Python fixes string hashing from
    # PYTHONHASHSEED at interpreter startup, so assigning it now would change
    # nothing in this process while reading exactly like a guarantee. It is set
    # by the sandbox before this interpreter starts; all this can do is confirm
    # it, and refuse to pretend otherwise if it was not.
    #
    # It matters: unseeded string hashing reorders every set and dict iteration
    # between two runs, which is enough to fail the determinism fixture on a
    # model that is perfectly deterministic: and that rejection lands on the
    # miner.
    actual = os.environ.get("PYTHONHASHSEED")
    if actual != str(seed):
        raise RuntimeError(
            f"{RUNTIME_FAULT}: PYTHONHASHSEED is {actual!r}, expected {seed!r}. It "
            "must be set before this interpreter starts, or string hashing is "
            "randomised and the determinism fixture is measuring the sandbox "
            "rather than the model"
        )
    # Both are pinned by the runtime lock, so a missing one is a broken runtime,
    # not an optional extra. Skipping the seeding quietly would leave the model
    # unseeded and fail the R06 determinism fixture, and that rejection would
    # land on the miner for the validator's own missing dependency.
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            f"{RUNTIME_FAULT}: numpy is not importable in the runtime, so its RNG "
            "cannot be seeded and the determinism fixture would measure the "
            "runtime rather than the model"
        ) from exc
    np.random.seed(seed)

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            f"{RUNTIME_FAULT}: torch is not importable in the runtime, so its RNG "
            "cannot be seeded"
        ) from exc
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def load_model(model_dir: Path, entry: str, seed: int, device: str):
    """Instantiate the miner's class and call its ``load()``.

    The model directory goes on the *end* of ``sys.path``: a submission may
    ship any file it likes, and appending means a file named after a runtime
    module (``onnx.py``, ``torch.py``) cannot be imported in place of the
    real one. The modules this runner itself needs are imported at module
    scope above for the same reason.
    """
    module_name, class_name = entry.split(":", 1)
    sys.path.append(str(model_dir))
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise AttributeError(f"{module_name} has no attribute {class_name!r}")

    model = cls(str(model_dir), seed=seed, device=device)
    loader = getattr(model, "load", None)
    if not callable(loader):
        # The parameter count is taken straight after this returns, so a model
        # that loads lazily inside translate() would be counted at nothing.
        raise AttributeError(f"{entry} has no callable load(); the contract requires one")
    loader()
    return model


#: Marker the validator greps for in stderr. A broken runtime is the network's
#: fault, and must not be attributed to the submission being loaded.
RUNTIME_FAULT = "SIGNET_RUNTIME_FAULT"


def torch_parameters() -> int:
    """Every parameter and buffer of every live torch module, deduplicated."""
    try:
        import torch
    except ImportError as exc:
        # Returning 0 here would be a silent catastrophe: the count feeds R05,
        # so every submission would read as declaring far more than it loads and
        # be rejected for a parameter misdeclaration: because the *validator's*
        # runtime lost torch. The runtime pins it, so this cannot happen without
        # something being badly wrong, and it says so instead of guessing.
        raise RuntimeError(
            f"{RUNTIME_FAULT}: torch is not importable in the runtime, so "
            "parameters cannot be counted by traversal"
        ) from exc

    seen: set = set()
    total = 0
    for obj in gc.get_objects():
        if not isinstance(obj, torch.nn.Module):
            continue
        for tensor in list(obj.parameters(recurse=True)) + list(obj.buffers(recurse=True)):
            ptr = tensor.data_ptr() if tensor.device.type != "meta" else 0
            key = (ptr, tensor.numel()) if ptr else id(tensor)
            if key in seen:
                continue
            seen.add(key)
            total += tensor.numel()
    return total


def _onnx_parameters(path: Path) -> tuple[int, bool]:
    """Parameters in an ONNX graph, and whether the figure is an estimate.

    Read exactly from the initializers when ``onnx`` is available. Without it
    the size is divided by a float32 element, which *understates* a float16
    graph twofold: so the estimate is reported rather than passed off as a
    count.
    """
    if onnx is None:
        return path.stat().st_size // _ONNX_BYTES_PER_PARAMETER, True
    model = onnx.load(str(path), load_external_data=True)
    total = 0
    for init in model.graph.initializer:
        n = 1
        for d in init.dims:
            n *= int(d)
        total += n
    return total, False


def _tflite_bundle_parameters(path: Path) -> tuple[int, bool]:
    """Parameters in a TFLite model or bundle. Always an estimate: the flat
    buffer is not parsed, only measured against a float16 element."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            size = sum(i.file_size for i in zf.infolist() if i.filename.endswith(".tflite"))
        return size // _TFLITE_BYTES_PER_PARAMETER, True
    return path.stat().st_size // _TFLITE_BYTES_PER_PARAMETER, True


def file_parameters(roots: list[Path]) -> tuple[dict[str, int], list[str]]:
    """Parameters in model files torch never loads as modules.

    A pose estimator shipped as ONNX or as a MediaPipe ``.task`` bundle counts
    against the cap exactly like a transformer does; only the way to count it
    differs.
    """
    counts: dict[str, int] = {}
    estimated: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            kind = _model_file_kind(path)
            if kind is None:
                continue
            n, is_estimate = (_onnx_parameters(path) if kind == "onnx"
                              else _tflite_bundle_parameters(path))
            counts[str(path)] = n
            if is_estimate:
                estimated.append(str(path))
    return counts, estimated


def _model_file_kind(path: Path) -> str | None:
    """Whether a file is an ONNX graph or a TFLite model, by content.

    Suffixes are the miner's to choose, so a keypoint estimator shipped as
    ``encoder.bin`` would otherwise be invisible to both this walk and the torch
    traversal, and the declared count would be checkable only against the part of
    the model that happened to be named conventionally.
    """
    suffix = path.suffix.lower()
    if suffix == ".onnx":
        return "onnx"
    if suffix in {".tflite", ".task"}:
        return "tflite"
    try:
        with open(path, "rb") as fh:
            head = fh.read(12)
    except OSError as exc:
        # Every file here was staged from an artifact whose digest the validator
        # already verified, so an unreadable one is the host's fault. Returning
        # None would drop it from the count, and the shortfall would surface as
        # the miner having misdeclared its parameters (R05).
        raise RuntimeError(
            f"{RUNTIME_FAULT}: {path} is in the staged model but could not be "
            f"read, so it cannot be counted: {type(exc).__name__}: {exc}"
        ) from exc
    if head[4:8] == b"TFL3":
        return "tflite"
    if zipfile.is_zipfile(path):
        return None
    # ONNX is a protobuf whose first field is ir_version (field 1, varint).
    if head[:1] == b"\x08" and path.stat().st_size > 1024:
        return "onnx"
    return None


def do_count(model_dir: Path, entry: str, seed: int, device: str, out: Path) -> int:
    # The reference is held for the whole traversal on purpose: the modules are
    # found by walking live objects, and a model nothing refers to is collected
    # before it can be counted: which reads as a submission declaring far more
    # than it loads.
    model = load_model(model_dir, entry, seed, device)
    torch_total = torch_parameters()
    assert model is not None
    # Only what the submission ships. A pose estimator the runtime provides to
    # everyone is the validator's, not the miner's, and is not charged to them;
    # one the miner ships in its own repository is.
    files, estimated = file_parameters([model_dir])
    record = {
        "torch_parameters": torch_total,
        "file_parameters": files,
        "estimated_files": estimated,
        "total_parameters": torch_total + sum(files.values()),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"total_parameters": record["total_parameters"]}), flush=True)
    return 0


def do_translate(model_dir: Path, entry: str, seed: int, device: str,
                 clips_dir: Path, out: Path) -> int:
    model = load_model(model_dir, entry, seed, device)

    # Sorted so the output order is a function of the input set alone, not of
    # filesystem iteration order on the validator's host.
    clips = sorted(p for p in clips_dir.iterdir() if p.suffix.lower() == ".mp4")
    print(f"{len(clips)} clips", file=sys.stderr, flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    started = time.monotonic()
    with open(out, "w", encoding="utf-8") as fh:
        for i, clip in enumerate(clips, 1):
            # Re-seeded per clip so a clip's output cannot depend on which
            # clips ran before it: the property the determinism gate tests.
            seed_everything(seed)
            record: dict = {"clip_id": clip.stem, "translation": ""}
            try:
                result = model.translate(str(clip))
                if isinstance(result, dict):
                    # A dict without "translation" is a contract violation, not
                    # an empty translation. Defaulting to "" would score it as a
                    # model that answered and said nothing, hiding the mistake
                    # behind a plausible zero.
                    if "translation" not in result:
                        raise ValueError(
                            "translate() returned a dict with no 'translation' key "
                            f"(keys: {sorted(result)})"
                        )
                    record["translation"] = str(result["translation"])
                elif isinstance(result, str):
                    record["translation"] = result
                else:
                    # str(None) is "None", which would be scored as though the
                    # model had produced that word.
                    raise TypeError(
                        f"translate() must return str or dict, got {type(result).__name__}"
                    )
            except Exception as exc:
                failures += 1
                record["error"] = f"{type(exc).__name__}: {exc}"
                print(f"{clip.stem}: {record['error']}", file=sys.stderr, flush=True)
                traceback.print_exc()
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i % 25 == 0:
                elapsed = time.monotonic() - started
                print(f"  {i}/{len(clips)}  {elapsed:.0f}s", file=sys.stderr, flush=True)

    print(f"wrote {len(clips)} lines, {failures} clip failures", file=sys.stderr, flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("count", "translate"), default="translate")
    ap.add_argument("--model-dir", default=os.environ.get("SIGNET_MODEL", "/model"))
    ap.add_argument("--entry", default=os.environ.get("SIGNET_ENTRY", "signet_model:Model"))
    ap.add_argument("--clips", default=os.environ.get("SIGNET_INPUT", "/clips"))
    ap.add_argument("--out", default=os.environ.get("SIGNET_OUTPUT", "/out/predictions.jsonl"))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SIGNET_SEED", "42")))
    ap.add_argument("--device", default=os.environ.get("SIGNET_DEVICE", "cuda"))
    ap.add_argument("--vram-gib", type=float,
                    default=float(os.environ.get("SIGNET_VRAM_GIB", "0")),
                    help="memory the submission may use; the same on every validator")
    ap.add_argument("--gpu-count", type=int,
                    default=int(os.environ.get("SIGNET_GPU_COUNT", "0")),
                    help="GPUs the submission is given; the same on every validator")
    args = ap.parse_args()

    # Both or neither. A budget with no device count does not define an
    # allocation, and running with no budget at all is only for a developer
    # driving this file by hand: a round always passes both.
    if args.vram_gib > 0:
        if args.gpu_count < 1:
            raise RuntimeError(
                f"{RUNTIME_FAULT}: a VRAM budget was given with no device count. "
                "The two together are the allocation; a total alone does not say "
                "whether it is one card or four"
            )
        print(f"vram: {cap_vram(args.vram_gib, args.gpu_count)}", file=sys.stderr, flush=True)
    seed_everything(args.seed)
    model_dir = Path(args.model_dir)
    if args.mode == "count":
        return do_count(model_dir, args.entry, args.seed, args.device, Path(args.out))
    return do_translate(model_dir, args.entry, args.seed, args.device,
                        Path(args.clips), Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
