"""Rounds of exactly 24 hours, numbered from the genesis.

The genesis is the instant round 1 opens: any minute of any day, in UTC. Round
``n`` opens exactly ``n - 1`` days after it and closes 24 hours after it opens,
so every round opens and closes at the same time of day. A genesis given as a
bare date means 00:00 UTC on that date. Uploads must finish before the close;
the API takes the completion call for a short grace period afterwards, because
the upload credential expires at the close and nothing can change the object by
then.

The API is the clock. A miner's CLI asks it which round is open rather than
computing it from a local clock that may be wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

ROUND_LENGTH = timedelta(days=1)


@dataclass(frozen=True)
class Round:
    id: int
    opens_at: datetime
    closes_at: datetime

    def to_dict(self) -> dict:
        return {
            "round_id": self.id,
            "opens_at": self.opens_at.isoformat(),
            "closes_at": self.closes_at.isoformat(),
        }


def genesis_start(genesis: date | datetime) -> datetime:
    """The instant round 1 opens, in UTC. A bare date means 00:00 UTC."""
    if isinstance(genesis, datetime):                # a datetime is a date too
        if genesis.tzinfo is None:
            raise ValueError("a genesis time needs a timezone; use UTC")
        return genesis.astimezone(timezone.utc)
    if isinstance(genesis, date):
        return datetime.combine(genesis, time(0, 0), tzinfo=timezone.utc)
    raise TypeError(f"a genesis is a date or a datetime, not {type(genesis).__name__}")


def parse_genesis(text: str) -> datetime:
    """The genesis from ``2027-01-05T14:00Z``, ``2027-01-05T14:00:00+00:00`` or
    ``2027-01-05`` (00:00 UTC). A time without a timezone is read as UTC.

    It must fall on a whole minute: every round opens at that time of day, and
    a stray second would only make the schedule harder to read.
    """
    text = text.strip()
    if "T" not in text and " " not in text:
        return genesis_start(date.fromisoformat(text))
    moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    if moment.second or moment.microsecond:
        raise ValueError(f"the genesis {text!r} is not on a whole minute")
    return moment


def round_by_id(genesis: date | datetime, round_id: int) -> Round:
    if round_id < 1:
        raise ValueError(f"round ids start at 1, got {round_id}")
    opens = genesis_start(genesis) + (round_id - 1) * ROUND_LENGTH
    return Round(round_id, opens, opens + ROUND_LENGTH)


def round_at(genesis: date | datetime, when: datetime) -> Round | None:
    """The round open at ``when``, or None before the first one."""
    if when.tzinfo is None:
        raise ValueError("round_at needs an aware datetime")
    elapsed = when - genesis_start(genesis)
    if elapsed < timedelta(0):
        return None
    return round_by_id(genesis, elapsed // ROUND_LENGTH + 1)
