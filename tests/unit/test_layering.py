"""Import layering.

The package claims that a miner can build and commit a submission, and that
anyone can re-score a published round, without installing torch, MediaPipe or
OpenCV. That claim is load-bearing (it is why the base dependency set is three
small packages instead of a multi-gigabyte tensor stack) and it decays silently
the moment someone adds a convenient top-level import.

So it is tested rather than documented. These modules must import with the heavy
dependencies made unavailable.
"""

from __future__ import annotations

import builtins
import importlib
import sys

import pytest

#: Modules that must never pull in a tensor, vision or video dependency.
LIGHT_MODULES = [
    "signet.common.constants",
    "signet.common.schemas",
    "signet.common.hashing",
    "signet.common.commitments",
    "signet.common.config",
    "signet.common.logging",
    "signet.common.chain",
    "signet.scoring.metrics",
    "signet.pose.layout",
    "signet.scoring.grounding",
    "signet.scoring.gates",
    "signet.scoring.aggregate",
    "signet.scoring.bootstrap",
    "signet.scoring.emissions",
    "signet.holdout.corpus",
    "signet.submission.safetensors",
    "signet.submission.architecture",
    "signet.submission.settings",
    "signet.submission.rounds",
    "signet.submission.payment",
    "signet.submission.protocol",
    "signet.submission.checks",
    "signet.submission.client",
    "signet.submission.state",
    "signet.submission.upload",
    "signet.submission.miner_flow",
    "signet.submission.cli_common",
    "signet.evaldata.bundle",
    "signet.evaldata.sync",
]

HEAVY = {"torch", "mediapipe", "cv2", "transformers", "numpy", "bittensor",
         "bittensor_core", "boto3", "botocore"}


@pytest.fixture
def no_heavy_imports(monkeypatch):
    """Make the heavy dependencies unimportable for the duration of a test."""
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        root = name.split(".")[0]
        if root in HEAVY:
            raise ImportError(f"{root} is not available in this layer")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    for module in list(sys.modules):
        if module.split(".")[0] in {"signet", "neurons"}:
            monkeypatch.delitem(sys.modules, module, raising=False)
    yield


@pytest.mark.parametrize("module", LIGHT_MODULES)
def test_imports_without_heavy_dependencies(module, no_heavy_imports):
    importlib.import_module(module)


