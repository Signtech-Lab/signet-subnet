"""Reading tensors out of a PyTorch pickle checkpoint without running its code.

Some weights the network builds on (SHuBERT's encoder, its fine-tuned DINOv2
extractors) are published only as ``torch.save`` pickles that also hold
training objects (argparse namespaces, omegaconf configs). ``torch.load`` with
``weights_only=True`` refuses them, and ``weights_only=False`` would let the
file run any code it likes. This loader sits between: the unpickler may build
tensors, storages and plain containers, and every other class it names is
replaced by an inert stub that records its name and arguments and does nothing.
Nothing from the file is ever imported or called.

Only a miner building starting weights and a validator setting up its feature
extractors run this, once, on files whose SHA-256 is pinned before they are
opened.
"""

from __future__ import annotations

import pickle
import types
from pathlib import Path
from typing import Any

#: (module, name) the unpickler may resolve to the real object.
_ALLOWED = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_parameter_with_state"),
    ("torch._tensor", "_rebuild_from_type_v2"),
    ("torch", "Tensor"),
    ("torch", "Size"),
    ("torch", "device"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "slice"),
    ("builtins", "complex"),
}


class Stub:
    """Stands in for any class the checkpoint names that is not a tensor."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs, self.state = args, kwargs, None

    def __setstate__(self, state):
        self.state = state

    def __call__(self, *args, **kwargs):
        return Stub(*args, **kwargs)

    def __setitem__(self, key, value):
        if self.state is None:
            self.state = {}
        if isinstance(self.state, dict):
            self.state[key] = value

    def append(self, value):
        self.state = [*(self.state or []), value]

    def extend(self, values):
        self.state = [*(self.state or []), *values]


def _stub_class(module: str, name: str) -> type:
    return type(name, (Stub,), {"__module__": f"stub.{module}"})


class _Unpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        return _stub_class(module, name)


_restricted_pickle = types.ModuleType("signet_restricted_pickle")
_restricted_pickle.Unpickler = _Unpickler
_restricted_pickle.load = lambda f, **kw: _Unpickler(f, **kw).load()
_restricted_pickle.__name__ = "pickle"


def load(path: Path) -> Any:
    """The checkpoint's object tree, tensors real, everything else stubbed."""
    import torch

    return torch.load(path, map_location="cpu", weights_only=False,
                      pickle_module=_restricted_pickle)


def tensors(tree: Any, prefix: str = "") -> dict[str, Any]:
    """Every tensor in a loaded tree, by dotted path."""
    import torch

    found: dict[str, Any] = {}
    if isinstance(tree, torch.Tensor):
        found[prefix.rstrip(".")] = tree
    elif isinstance(tree, dict):
        for key, value in tree.items():
            found.update(tensors(value, f"{prefix}{key}."))
    return found
