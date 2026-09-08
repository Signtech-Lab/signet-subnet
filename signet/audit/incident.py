"""Evidence for a round that paid nobody.

Abstention is the right response to a validator's own failure — a broken GPU, an
unreachable store, a runtime that will not pull — because the alternative is
charging miners for it. Spec 2 made that change deliberately.

But abstention is also the cheapest attack available to a validator, and it
leaves no trace. A round that abstains pays nobody, and "my GPU failed" is
unfalsifiable when nothing records the claim. A validator who abstains whenever
a rival is about to take the lead is, from outside, indistinguishable from a
validator with unreliable hardware. Over a few rounds that is deniable; the
point of this file is to make it countable.

An incident record states, in a content-addressed document: which round, what
failed, whose submissions were in flight when it did, and that no weights were
set. It is published exactly where a scored round's bundle would have gone, so
an absence in the record sequence is itself visible — a validator who abstains
without publishing one has skipped a round with no explanation at all, which is
a different and more obvious thing to be caught doing.

None of this stops an abstention. It is not meant to: a validator with a genuine
fault must be able to abstain, immediately, without asking permission. What it
does is put the claim on the record, in order, so the pattern is legible to
anyone who reads the sequence.
"""

from __future__ import annotations

import hashlib
from typing import Any

from signet.common.hashing import canonical_json

SCHEMA = "signet-incident/1"

#: Faults that are the validator's own, and therefore legitimate grounds to
#: abstain. Anything outside this set is a bug in the caller: a submission's
#: failure is a rejection with a code, not an incident.
CATEGORIES = frozenset(
    {
        "corpus",  # the draw could not be made legally (cooldown, diversity)
        "runtime",  # the network runtime would not pull or would not start
        "store",  # a submission's bytes could not be fetched, not the miner's fault
        "scoring",  # the metric stack failed or was degraded
        "chain",  # commitments could not be read, or weights could not be set
        "host",  # the validator's own machine: disk, GPU, memory
    }
)


def build(
    round_id: int,
    category: str,
    detail: str,
    *,
    hotkeys_in_flight: list[str] | None = None,
    scoring_environment: dict[str, Any] | None = None,
    kind: str = "unknown",
) -> dict[str, Any]:
    """Assemble an incident record for a round that will not be scored.

    ``detail`` is the operator-facing reason, verbatim. It is not sanitised
    here: an incident record whose text has been tidied into a category name
    tells the reader nothing they could not have guessed.
    """
    if category not in CATEGORIES:
        raise ValueError(
            f"unknown incident category {category!r}; expected one of {sorted(CATEGORIES)}. "
            "A submission's own failure is a rejection code, not an incident."
        )

    body: dict[str, Any] = {
        "schema": SCHEMA,
        "round_id": round_id,
        "kind": kind,
        "spec_version": _spec_version(),
        "category": category,
        "detail": detail,
        # Named so a pattern of abstentions that always spares or always
        # excludes the same party is visible without needing the round's data.
        "hotkeys_in_flight": sorted(hotkeys_in_flight or []),
        "scoring_environment": scoring_environment or {},
        # Stated explicitly rather than implied by absence: a reader should not
        # have to infer from a missing field that nobody was paid.
        "weights_set": False,
        "emissions_distributed": 0.0,
    }
    return {**body, "root": root(body)}


def _spec_version() -> int:
    from signet import __spec_version__

    return __spec_version__


def root(body: dict[str, Any]) -> str:
    without_root = {k: v for k, v in body.items() if k != "root"}
    return hashlib.sha256(canonical_json(without_root)).hexdigest()


def verify(incident: dict[str, Any]) -> list[str]:
    """Every internal inconsistency found. Empty means the record checks out."""
    problems: list[str] = []

    if incident.get("schema") != SCHEMA:
        problems.append(f"unknown incident schema {incident.get('schema')!r}")
    if (actual := root(incident)) != incident.get("root"):
        problems.append(f"root {incident.get('root')} does not match contents ({actual})")
    if incident.get("category") not in CATEGORIES:
        problems.append(f"unknown category {incident.get('category')!r}")
    if not str(incident.get("detail") or "").strip():
        problems.append("no reason given for the abstention")
    # An incident that paid someone is not an incident; it is a scored round
    # wearing an excuse.
    if incident.get("weights_set"):
        problems.append("incident claims weights were set")
    if float(incident.get("emissions_distributed") or 0.0) != 0.0:
        problems.append(
            f"incident distributed {incident['emissions_distributed']} emissions"
        )
    return problems
