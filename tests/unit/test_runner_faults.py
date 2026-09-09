"""The in-sandbox runner must never degrade quietly.

Every number this file produces is read by a gate that can reject a miner. A
parameter count that silently misses a file surfaces as R05, "you declared more
than you loaded". An RNG that silently went unseeded surfaces as R06, "your model
is not deterministic". Both rejections name the miner for a fault on the
validator's side of the boundary, and both are unappealable, because the miner
cannot reproduce them.

So the rule these tests hold is narrow: when the runner cannot do what it was
asked, it raises the RUNTIME_FAULT marker the validator reads as infrastructure,
and never returns a plausible-looking answer instead.
"""

from __future__ import annotations

import builtins
import os
import stat
import sys
import types

import pytest

from signet.validator import run_model as rm


class TestAnUnreadableModelFileIsNotZeroParameters:
    """Every file under the staged model came out of an artifact whose digest the
    validator verified before mounting it, so one that cannot be read is the
    host's fault, not the submission's."""

    @pytest.fixture
    def unreadable(self, tmp_path):
        path = tmp_path / "encoder.bin"
        path.write_bytes(b"\x08\x07" + b"\x00" * 4096)
        path.chmod(0)
        yield path
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)

    @pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file anyway")
    def test_the_kind_check_raises_rather_than_returning_none(self, unreadable):
        with pytest.raises(RuntimeError, match=rm.RUNTIME_FAULT):
            rm._model_file_kind(unreadable)

    @pytest.mark.skipif(os.geteuid() == 0, reason="root reads a mode-000 file anyway")
    def test_the_walk_fails_instead_of_undercounting(self, unreadable, tmp_path):
        """This is the path that matters: `file_parameters` skipped every file the
        kind check could not classify, so an unreadable one contributed nothing
        and the shortfall was charged to the miner as a misdeclaration."""
        with pytest.raises(RuntimeError, match=rm.RUNTIME_FAULT):
            rm.file_parameters([tmp_path])

    def test_a_readable_file_that_is_not_a_model_is_still_just_skipped(self, tmp_path):
        """The guard is about unreadable files, not about being strict: a README
        beside the weights is not a model file and must not fail the count."""
        (tmp_path / "README.md").write_text("hello", encoding="utf-8")
        assert rm.file_parameters([tmp_path]) == ({}, [])


class TestSeedingNeverSilentlyDoesNotHappen:
    """Randomised string hashing, numpy and torch each reorder or perturb enough
    to fail the determinism fixture on a model that is perfectly deterministic."""

    @pytest.fixture(autouse=True)
    def hashseed(self, monkeypatch):
        monkeypatch.setenv("PYTHONHASHSEED", "42")

    def blocking(self, monkeypatch, blocked: str):
        real = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name == blocked or name.startswith(blocked + "."):
                raise ImportError(f"no module named {name!r}")
            return real(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", guarded)

    @pytest.mark.parametrize("missing", ["numpy", "torch"])
    def test_a_runtime_missing_an_rng_is_a_fault_not_a_skipped_seed(
        self, monkeypatch, missing
    ):
        """Both are pinned by the runtime lock, so a missing one is a broken
        runtime. Passing over it left the RNG unseeded and blamed the miner."""
        self.blocking(monkeypatch, missing)
        with pytest.raises(RuntimeError, match=rm.RUNTIME_FAULT) as caught:
            rm.seed_everything(42)
        assert missing in str(caught.value)

    def test_a_missing_hashseed_is_still_refused(self, monkeypatch):
        """It cannot be set from here: Python fixes string hashing at interpreter
        startup. The sandbox sets it, and this confirms it arrived."""
        monkeypatch.delenv("PYTHONHASHSEED")
        with pytest.raises(RuntimeError, match=rm.RUNTIME_FAULT):
            rm.seed_everything(42)

    def test_the_wrong_hashseed_is_refused_too(self, monkeypatch):
        """Set, but not to the declared seed: the fixture's two runs and the
        scored run would hash differently from each other."""
        monkeypatch.setenv("PYTHONHASHSEED", "7")
        with pytest.raises(RuntimeError, match=rm.RUNTIME_FAULT):
            rm.seed_everything(42)

    def test_a_complete_runtime_seeds_without_complaint(self):
        """The positive case, and it needs a complete runtime to be meaningful.
        The scoring environment deliberately does not carry torch, so on a host
        without it this asserts nothing and skips rather than failing for the
        very reason the tests above are about."""
        pytest.importorskip("numpy")
        pytest.importorskip("torch")
        rm.seed_everything(42)


class TestAMissingTorchIsNeverCountedAsZero:
    def test_the_traversal_raises_rather_than_returning_nothing(self, monkeypatch):
        """0 here would make every submission look like it declared far more than
        it loaded, and the whole round would be rejected for R05."""
        real = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name == "torch":
                raise ImportError("no module named 'torch'")
            return real(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", guarded)
        with pytest.raises(RuntimeError, match=rm.RUNTIME_FAULT):
            rm.torch_parameters()


class TestTheBudgetMustBeFreeNotMerelyFit:
    """A card large enough for the budget still cannot deliver it while another
    process holds part of it. The submission then OOMs inside its own `load()`,
    which the round scores as R03: the miner shipping a model that does not load,
    for memory the miner never had.

    The margin is thinner than it looks: measured on a 47.4 GiB card, one
    unrelated 3.6 GiB job leaves 43 GiB free, so a second small tenant is all it
    takes to put the promised 40 GiB out of reach.
    """

    @pytest.fixture
    def cuda(self, monkeypatch):
        """A fake torch, so this runs on a host with no GPU and on one whose GPU
        is busy: neither could exercise both branches otherwise."""
        state = {"total": 47.4, "free": 47.0, "fractions": []}

        class Properties:
            def __init__(self, total):
                self.total_memory = int(total * 1024 ** 3)

        fake = types.ModuleType("torch")
        fake.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_properties=lambda i: Properties(state["total"]),
            mem_get_info=lambda i: (int(state["free"] * 1024 ** 3),
                                    int(state["total"] * 1024 ** 3)),
            set_per_process_memory_fraction=lambda f, i: state["fractions"].append(f),
        )
        monkeypatch.setitem(sys.modules, "torch", fake)
        return state

    def test_a_card_with_the_budget_free_is_capped_and_runs(self, cuda):
        report = rm.cap_vram(40, 1)
        assert cuda["fractions"], "the cap was never applied"
        assert "40" in report

    def test_a_co_tenant_holding_part_of_the_card_is_the_hosts_fault(self, cuda):
        """The number that matters: the card fits the budget, so the old check
        passed, and only 40.0 GiB of it is free."""
        cuda["free"] = 40.0 - 0.1
        with pytest.raises(RuntimeError, match=rm.RUNTIME_FAULT) as caught:
            rm.cap_vram(40, 1)
        message = str(caught.value)
        assert "free" in message
        assert "co-tenant" in message

    def test_it_refuses_before_capping_rather_than_after(self, cuda):
        """Applying the fraction first would leave the process configured for a
        budget the card cannot honour, and the failure would arrive later, inside
        the submission, where it reads as the submission's."""
        cuda["free"] = 1.0
        with pytest.raises(RuntimeError, match=rm.RUNTIME_FAULT):
            rm.cap_vram(40, 1)
        assert cuda["fractions"] == []

    def test_a_card_smaller_than_the_budget_is_still_refused(self, cuda):
        """The check this one sits beside, kept honest: a small card fails on
        size before free memory is ever consulted."""
        cuda["total"], cuda["free"] = 24.0, 24.0
        with pytest.raises(RuntimeError, match="cannot be enforced on it"):
            rm.cap_vram(40, 1)
