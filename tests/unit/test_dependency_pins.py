"""Two files pin dependencies. They must not disagree.

`constraints.txt` pins the versions that decide numbers and is applied to any
install. `requirements-validator.lock` freezes the whole environment those sat
in. Keeping both is deliberate — they answer different questions — but it
creates the obvious failure: someone upgrades one and not the other, and a
validator installing from the lock scores differently from CI installing under
the constraints, with nothing anywhere saying so.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _pins(path: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if "==" not in line:
            continue
        name, _, version = line.partition("==")
        pins[name.strip().lower().replace("_", "-")] = version.strip()
    return pins


def test_both_pin_files_exist():
    assert (ROOT / "constraints.txt").is_file()
    assert (ROOT / "requirements-validator.lock").is_file()


def test_the_lock_and_the_constraints_agree():
    constraints = _pins(ROOT / "constraints.txt")
    lock = _pins(ROOT / "requirements-validator.lock")
    assert constraints, "constraints.txt pins nothing"
    assert lock, "the lock pins nothing"

    disagreements = [
        f"{name}: constraints {version}, lock {lock[name]}"
        for name, version in constraints.items()
        if name in lock and lock[name] != version
    ]
    assert not disagreements, (
        "the two pin files disagree, so which one you install from changes the "
        f"scores: {disagreements}"
    )


def test_the_lock_covers_what_the_constraints_pin():
    """A package constrained but absent from the lock means the lock was
    regenerated in an environment that no longer has it."""
    constraints = _pins(ROOT / "constraints.txt")
    lock = _pins(ROOT / "requirements-validator.lock")
    # torch and friends are validator-only extras; they are in both here, but
    # the check is that nothing constrained is silently missing.
    missing = sorted(name for name in constraints if name not in lock)
    assert not missing, f"constrained but absent from the lock: {missing}"


def test_the_lock_is_actually_pinned():
    """A lock with a range in it is not a lock."""
    text = (ROOT / "requirements-validator.lock").read_text(encoding="utf-8")
    loose = [
        line.strip()
        for line in text.splitlines()
        if (stripped := line.split("#")[0].strip())
        and "==" not in stripped
        and re.search(r"[<>~!]=|[<>]", stripped)
    ]
    assert not loose, f"unpinned requirements in the lock: {loose}"
