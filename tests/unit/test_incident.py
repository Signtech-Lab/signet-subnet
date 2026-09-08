"""An incident record has to be as hard to fake as a scored round.

Abstention is the cheapest attack a validator has: it pays nobody, and "my GPU
failed" is unfalsifiable. These tests exist so the record of that claim cannot
be edited after the fact, cannot be blank, and cannot quietly describe a round
that actually paid someone.
"""

from __future__ import annotations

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
