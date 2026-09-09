"""An incident record has to be as hard to fake as a scored round.

Abstention is the cheapest attack a validator has: it pays nobody, and "my GPU
failed" is unfalsifiable. These tests exist so the record of that claim cannot
be edited after the fact, cannot be blank, and cannot quietly describe a round
that actually paid someone.
"""

from __future__ import annotations

import json
import logging
import re

import pytest

from signet.audit import incident as I


def built(**kw):
    args = {
        "round_id": 12,
        "category": "host",
        "detail": "GPU fell off the bus mid-round",
        "hotkeys_in_flight": ["5Bob" + "0" * 44, "5Alice" + "0" * 42],
    }
    args.update(kw)
    return I.build(args.pop("round_id"), args.pop("category"), args.pop("detail"), **args)


def test_a_clean_incident_verifies():
    assert I.verify(built()) == []


def test_editing_the_reason_breaks_the_root():
    """The reason is the whole claim. If it can be rewritten later, the record
    documents nothing."""
    record = built()
    record["detail"] = "a more flattering explanation"
    assert any("root" in p for p in I.verify(record))


def test_an_incident_may_not_have_paid_anyone():
    record = built()
    record["weights_set"] = True
    record["root"] = I.root(record)
    assert any("weights were set" in p for p in I.verify(record))


def test_an_incident_may_not_distribute_emissions():
    record = built()
    record["emissions_distributed"] = 0.25
    record["root"] = I.root(record)
    assert any("distributed" in p for p in I.verify(record))


def test_a_blank_reason_is_refused():
    record = built()
    record["detail"] = "   "
    record["root"] = I.root(record)
    assert any("no reason given" in p for p in I.verify(record))


def test_a_submission_failure_is_not_an_incident():
    """A miner's model crashing is a rejection with a code. Filing it as an
    incident would let a validator dress a normal rejection as its own fault and
    withhold the whole round's emissions."""
    with pytest.raises(ValueError, match="rejection code"):
        I.build(3, "miner_model_crashed", "their model raised")


def test_who_was_in_flight_is_recorded_and_ordered():
    """A pattern of abstentions that always spares or always excludes the same
    party is only visible if the participants are named."""
    record = built()
    assert record["hotkeys_in_flight"] == sorted(record["hotkeys_in_flight"])
    assert len(record["hotkeys_in_flight"]) == 2


def test_every_category_builds():
    for category in I.CATEGORIES:
        assert I.verify(I.build(1, category, "something broke")) == []


# ---------------------------------------------------------------------------
# Every abstention leaves a record
# ---------------------------------------------------------------------------

class TestTheRoundLoopFilesOneEveryTime:
    """`docs/validator.md` says "publish the incident every time, including when
    the cause is embarrassing", and `publish_incident`'s own docstring says
    "written for every abstention". Two of the round loop's four abstention paths
    did not call it: a chain read that failed, and any unforeseen exception. Both
    logged and moved on, so the public history was identical to the validator
    having been switched off, and the gap sat exactly where the causes nobody
    predicted are.
    """

    def loop(self):
        from neurons import validator

        return validator

    def test_every_abstention_the_loop_catches_names_a_category(self):
        """Read off the source: the loop is a `while True` around one call, and
        importing it to drive it would need a chain, a wallet and a GPU."""
        import inspect

        source = inspect.getsource(self.loop().main)
        caught = re.findall(r"except ([A-Za-z]+)", source)
        assert "ChainUnavailable" in caught
        assert "CorpusError" in caught
        assert "Exception" in caught, "the catch-all is what makes this loop survive"
        # Every handler that abstains records it. KeyboardInterrupt returns
        # rather than abstaining, so it is the one that must not.
        recording = source.count("record_abstention(")
        assert recording >= 4, (
            f"only {recording} abstention paths file an incident; the loop catches "
            f"{caught}"
        )

    def test_a_round_that_could_not_be_numbered_writes_nothing(self, tmp_path, caplog):
        """`current_block` failing leaves round_id at -1. An incident named for
        round -1 sorts before every real round and collides with the next one, so
        it is a worse record than none."""
        with caplog.at_level(logging.ERROR):
            self.loop().record_abstention(tmp_path, -1, "chain", "no route to the chain")
        assert list(tmp_path.iterdir()) == []
        assert "could not be numbered" in caplog.text

    def test_a_numbered_round_writes_an_incident_that_verifies(self, tmp_path):
        self.loop().record_abstention(tmp_path, 12, "chain", "no route to the chain")
        written = list(tmp_path.iterdir())
        assert [p.name for p in written] == ["round_000012.incident.json"]
        record = json.loads(written[0].read_text(encoding="utf-8"))
        assert record["category"] == "chain"
        assert I.verify(record) == []

    def test_a_records_directory_it_cannot_write_does_not_kill_the_loop(
        self, tmp_path, monkeypatch, caplog
    ):
        """This runs inside an exception handler. Letting it raise would turn a
        recoverable abstention into a crash, and the validator would stop scoring
        rounds it could have scored."""
        validator = self.loop()

        def unwritable(*args, **kwargs):
            raise OSError("read-only file system")

        monkeypatch.setattr(validator, "publish_incident", unwritable)
        with caplog.at_level(logging.ERROR):
            validator.record_abstention(tmp_path, 12, "host", "a disk that is gone")
        assert "could not publish the incident" in caplog.text

    def test_every_category_the_loop_uses_is_a_real_one(self):
        import inspect

        source = inspect.getsource(self.loop().main)
        used = set(re.findall(r'record_abstention\([^)]*?,\s*"([a-z]+)"', source, re.S))
        assert used, "no categories found; the check would be vacuous"
        assert used <= I.CATEGORIES, f"{used - I.CATEGORIES} are not incident categories"
