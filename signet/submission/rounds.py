"""Daily rounds on the UTC calendar.

Round 1 opens at 00:00 UTC on the genesis date, and round ``n`` opens exactly
``n - 1`` days later and closes 24 hours after it opens. Uploads must finish
before the close; the API takes the completion call for a short grace period
afterwards, because the upload credential expires at the close and nothing can
change the object by then.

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


def _genesis_start(genesis: date) -> datetime:
    return datetime.combine(genesis, time(0, 0), tzinfo=timezone.utc)


def round_by_id(genesis: date, round_id: int) -> Round:
    if round_id < 1:
        raise ValueError(f"round ids start at 1, got {round_id}")
    opens = _genesis_start(genesis) + (round_id - 1) * ROUND_LENGTH
    return Round(round_id, opens, opens + ROUND_LENGTH)


def round_at(genesis: date, when: datetime) -> Round | None:
    """The round open at ``when``, or None before the first one."""
    if when.tzinfo is None:
        raise ValueError("round_at needs an aware datetime")
    elapsed = when - _genesis_start(genesis)
    if elapsed < timedelta(0):
        return None
    return round_by_id(genesis, elapsed // ROUND_LENGTH + 1)
