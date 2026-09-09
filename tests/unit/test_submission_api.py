"""What a submission is allowed to import from the validator's own package.

The sandbox binds the `signet` package read-only at `/signet` and puts it on
`PYTHONPATH`, so a submission can import from it, and the reference model does:
it takes the keypoint layout rather than restating 543 landmark indices of its
own. That makes the package a real interface between the validator and every
miner, whether or not it was designed as one.

It behaved like an undocumented one for three specs. `signet.pose.layout` used to
export `SCORED_LANDMARKS`; it was renamed to `BODY_HAND_LANDMARKS`, and the
published reference model went on importing the old name. Nothing failed at the
rename. It failed on a validator, at round time, as

    ImportError: cannot import name 'SCORED_LANDMARKS' from 'signet.pose.layout'

which the round scored as **R03, "model did not load"**: a rejection that reads as
the miner shipping a broken model, for a rename on the validator's side, and one
the miner cannot reproduce or appeal.

So the surface is written down here. Adding to it is free. Renaming or removing
anything in it breaks submissions already frozen on chain, and has to be a
deliberate spec change that fails this test first.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: The published interface. Every name a submission may import, by module.
SUBMISSION_API: dict[str, tuple[str, ...]] = {
    "signet.pose.layout": (
        # Shape of a pose array: [frames, N_LANDMARKS, N_CHANNELS].
        "N_LANDMARKS",
        "N_CHANNELS",
        # Which landmarks carry the signal, and where each group sits.
        "BODY_HAND_LANDMARKS",
        "POSE_SLICE",
        "FACE_SLICE",
        "LEFT_HAND_SLICE",
        "RIGHT_HAND_SLICE",
        # Named indices, so a model normalising by shoulder width does not
        # hard-code 11 and 12.
        "POSE_LEFT_SHOULDER",
        "POSE_RIGHT_SHOULDER",
        "X",
        "Y",
        "Z",
        # The same check the validator applies to its own reference extraction.
        "validate_pose",
    ),
    "signet.pose.extract": ("HolisticExtractor",),
}


class TestThePublishedSurfaceExists:
    @pytest.mark.parametrize("module", sorted(SUBMISSION_API))
    def test_the_module_imports(self, module):
        pytest.importorskip(module)

    @pytest.mark.parametrize(
        ("module", "name"),
        [(m, n) for m, names in sorted(SUBMISSION_API.items()) for n in names],
    )
    def test_every_published_name_is_still_exported(self, module, name):
        """A rename that reaches a validator is charged to the miner as R03."""
        imported = pytest.importorskip(module)
        assert hasattr(imported, name), (
            f"{module}.{name} is part of the submission interface and is gone. "
            "Every submission frozen on chain that imports it now fails to load, "
            "and the round blames the miner. Keep the name, or make this a spec "
            "change and say so in docs/miner.md and CHANGELOG.md."
        )


class TestTheReferenceModelStaysInsideIt:
    """The reference model is what miners copy, so what it imports is what they
    will import. It may not reach past the published surface."""

    def imports(self) -> list[tuple[int, str, str]]:
        source = (ROOT / "reference_model" / "signet_model.py").read_text(encoding="utf-8")
        found = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("signet"):
                for alias in node.names:
                    found.append((node.lineno, node.module, alias.name))
        return found

    def test_it_imports_something_from_the_package(self):
        """Otherwise the check below passes by testing nothing."""
        assert self.imports()

    def test_it_imports_nothing_outside_the_published_surface(self):
        outside = [
            f"signet_model.py:{line}: {module}.{name}"
            for line, module, name in self.imports()
            if name not in SUBMISSION_API.get(module, ())
        ]
        assert not outside, (
            "the reference model reaches past the documented surface, so miners "
            f"will copy an import the subnet has not promised to keep: {outside}"
        )


def test_the_surface_is_documented_where_miners_will_look():
    """A pinned interface nobody is told about is still a trap: a miner who does
    not know it exists restates the layout by hand and drifts from the validator's."""
    text = (ROOT / "docs" / "miner.md").read_text(encoding="utf-8")
    for module in SUBMISSION_API:
        assert module in text, f"docs/miner.md does not mention {module}"
