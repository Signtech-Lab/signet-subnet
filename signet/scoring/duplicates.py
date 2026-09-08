"""One model, one arena slot.

Emissions pay 25% by score and 75% down a curve — ``exp(-0.45 x rank)``, which
hands rank 1 about 36.6% of the arena, rank 2 23.4%, rank 3 14.9%. That curve
exists to reward being *better than the field*.

It has an obvious exploit if nothing checks for it. A miner who registers three
hotkeys and submits the same model three times takes ranks 1, 2 and 3 and
collects roughly 75% of the arena instead of 37% — a little over twice the
return for no additional work, paid for by every honest competitor. Registration
is the only cost, and it is one-off against a per-round payout.

Weights are public here by design: anyone can download any submission. So the
same attack is available to a stranger, who can copy a leading model and
resubmit it unchanged. That makes *which* copy survives the important question,
and it cannot be decided by score — the scores are identical, because the model
is identical.

**It is decided by commitment order.** The submission whose commitment landed in
the earliest block keeps its rank; later identical submissions are rejected.
Copying a published model therefore earns nothing, and being copied costs the
original nothing.

**Duplicates are detected by behaviour, not by bytes.** Comparing weight hashes
alone would be defeated by flipping a single padding byte, which changes every
hash and nothing else. Two submissions that produced byte-identical translations
across 300 held-out clips are the same model whatever their files hash to;
producing identical output on unseen data without being the same model is not
something a competitor can do by accident.

An exact file-hash match is still reported, because it says something different
and worth publishing: not merely equivalent behaviour but a literal copy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from signet.common.hashing import canonical_json


def output_digest(translations: dict[str, str]) -> str:
    """A submission's behavioural fingerprint over one round's clips.

    Canonical JSON of clip_id -> translation, so the digest depends on what the
    model said and not on iteration order, and two validators computing it for
    the same submission agree.
    """
    return hashlib.sha256(canonical_json(dict(sorted(translations.items())))).hexdigest()


@dataclass(frozen=True)
class Duplicate:
    """A submission superseded by an earlier, identical one."""

    hotkey: str
    original: str
    #: True when the repositories are byte-identical, not merely equivalent.
    exact_files: bool

    @property
    def detail(self) -> str:
        what = "an identical repository" if self.exact_files else "identical output"
        return (
            f"{what} to {self.original}, which committed earlier; "
            "one model earns one rank"
        )


def find_duplicates(
    submissions: list[tuple[str, str, str, int]],
) -> dict[str, Duplicate]:
    """Map each superseded hotkey to the submission it duplicates.

    ``submissions`` is ``(hotkey, output_digest, files_digest, commitment_block)``
    for every submission that was actually scored. Rejected submissions are not
    passed in: they earn nothing already, and grouping them would let a miner
    trigger a rival's rejection by submitting a deliberately broken clone.

    Ties on block are broken by hotkey so that every validator, seeing the same
    chain state, reaches the same answer. A tie means two commitments landed in
    one block, which is rare and must still be resolved identically everywhere.
    """
    by_behaviour: dict[str, list[tuple[str, str, int]]] = {}
    for hotkey, digest, files_digest, block in submissions:
        if not digest:
            # A submission that produced no output cannot be compared this way.
            # It also cannot win an arena rank, so it needs no dedup.
            continue
        by_behaviour.setdefault(digest, []).append((hotkey, files_digest, int(block)))

    duplicates: dict[str, Duplicate] = {}
    for group in by_behaviour.values():
        if len(group) < 2:
            continue
        # Earliest commitment wins; hotkey breaks a same-block tie.
        ordered = sorted(group, key=lambda row: (row[2], row[0]))
        original_hotkey, original_files, _ = ordered[0]
        for hotkey, files_digest, _ in ordered[1:]:
            duplicates[hotkey] = Duplicate(
                hotkey=hotkey,
                original=original_hotkey,
                exact_files=bool(files_digest) and files_digest == original_files,
            )
    return duplicates


def files_digest(files_sha256: dict[str, str]) -> str:
    """A stable digest over a submission's declared file hashes."""
    return hashlib.sha256(canonical_json(dict(sorted(files_sha256.items())))).hexdigest()
