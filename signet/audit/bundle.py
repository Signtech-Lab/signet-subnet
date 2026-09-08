"""A round's evidence, packaged so a stranger can check it.

"Disputes settle by execution" is only true if someone other than the validator
can do the checking. A round record alone does not permit that: it is a JSON
file asserting some numbers, published by the party those numbers benefit or
indict, describing work done against data nobody else can see.

An audit bundle turns that assertion into something falsifiable. It is
content-addressed — every field feeds one root digest, so any edit changes the
root — and the root is meant to be committed on chain, which timestamps it and
binds it to the validator's identity using the mechanism the subnet already has.
No new signing key, and unlike a signature, a commitment cannot be quietly
re-issued for a different bundle later.

**What a verifier can establish without any cooperation:**

* The bundle is internally consistent — every composite score follows from its
  own published components, every emission weight follows from the published
  scores, every rejection follows from the published gates. This is the check
  that catches a validator whose arithmetic favours someone.
* The bundle is unaltered since the root was committed.
* Which model was executed: each submission carries its manifest digest and the
  per-file hashes the validator verified before running it.
* What produced the numbers: the scoring environment, down to the library
  versions and a hash of the scoring source.

**What needs the corpus, and how the bundle handles that:**

The references cannot be published — the clips rotate back into the pool, and
disclosing them ends their usefulness. So the bundle carries a *Merkle root*
over the round's references instead. That fixes them at round freeze without
revealing them. When a clip later rotates out and is disclosed, an inclusion
proof shows the reference used was the committed one, and the metric can be
recomputed against it.

That is the property timelock encryption buys in other designs, obtained here
from a commitment: a validator cannot decide the references after seeing the
outputs, because the root was fixed and published before the outputs existed.

**What the bundle deliberately does not contain:** the clips, the references,
and the submissions' translations of them. A translation of a held-out clip is a
lossy copy of its reference; publishing 270 a round would leak the corpus a clip
at a time. Per-clip *scores* are published instead, which is what the leadership
bootstrap resamples, so that decision stays replayable.
"""

from __future__ import annotations

import hashlib
from typing import Any

from signet.audit import merkle
from signet.common import constants as C
from signet.common.hashing import canonical_json

SCHEMA = "signet-audit-bundle/1"

#: Tolerance when re-deriving a published float. Metrics are quantised to
#: METRIC_DECIMALS before they are recorded, so an exact equality check would
#: fail on the last place for reasons that are not misconduct.
_TOLERANCE = 10.0 ** -(C.METRIC_DECIMALS - 1)


def reference_leaf(clip_id: str, reference: str) -> bytes:
    """The committed form of one clip's reference.

    The clip id is bound in so a reference cannot be moved to a different clip,
    and the reference is hashed so the leaf itself discloses nothing.
    """
    payload = canonical_json({"clip_id": clip_id, "reference_sha256": _sha(reference)})
    return merkle.leaf_hash(payload)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def corpus_commitment(references: dict[str, str]) -> dict[str, Any]:
    """Commit to the round's references without publishing them."""
    if not references:
        raise ValueError("a round commits to at least one reference")
    ordered = sorted(references)
    leaves = [reference_leaf(cid, references[cid]) for cid in ordered]
    return {
        "algorithm": "sha256-merkle/domain-separated",
        "leaf": "sha256(0x00 || canonical_json({clip_id, reference_sha256}))",
        "clip_ids": ordered,
        "n_clips": len(ordered),
        "root": merkle.root(leaves).hex(),
    }


def inclusion_proof(references: dict[str, str], clip_id: str) -> dict[str, Any]:
    """Prove one disclosed reference was among those committed."""
    ordered = sorted(references)
    if clip_id not in references:
        raise KeyError(f"{clip_id!r} is not in this round's references")
    leaves = [reference_leaf(cid, references[cid]) for cid in ordered]
    index = ordered.index(clip_id)
    return {
        "clip_id": clip_id,
        "reference_sha256": _sha(references[clip_id]),
        "path": [list(step) for step in merkle.proof(leaves, index)],
    }


def verify_disclosure(commitment: dict[str, Any], clip_id: str, reference: str,
                      path: list) -> bool:
    """Check a disclosed reference against a published corpus commitment."""
    leaf = reference_leaf(clip_id, reference)
    steps = [(side, digest) for side, digest in path]
    return merkle.verify(leaf, steps, bytes.fromhex(commitment["root"]))


def build(record: dict[str, Any], references: dict[str, str] | None = None,
          manifests: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Assemble a bundle from a published round record.

    The commitment normally comes from the record, where the round put it at
    draw time — before any submission ran, which is what makes it evidence.
    ``references`` is accepted only for re-deriving a bundle from an older
    record that predates the field, and a record carrying both must agree:
    committing to a different reference set after the fact is the exact move
    this is here to prevent.

    ``manifests`` maps hotkey to the manifest the validator executed, so a
    verifier can see which bytes were run.
    """
    committed = record.get("corpus_commitment") or {}
    if references is not None:
        recomputed = corpus_commitment(references)
        if committed and committed.get("root") != recomputed["root"]:
            raise ValueError(
                "the references given do not match the commitment this round published "
                f"({recomputed['root'][:16]}... vs {str(committed.get('root'))[:16]}...)"
            )
        committed = recomputed
    if not committed:
        raise ValueError(
            "this record carries no corpus commitment and no references were given; "
            "a bundle without one cannot show what the round scored against"
        )

    body: dict[str, Any] = {
        "schema": SCHEMA,
        "round_id": record["round_id"],
        "kind": record.get("kind", "unknown"),
        "spec_version": _spec_version(),
        "scoring_environment": record.get("scoring_environment") or {},
        "corpus_commitment": committed,
        "submissions": [_submission(s, (manifests or {}).get(s["hotkey"]))
                        for s in record["submissions"]],
        "weights": record.get("weights", {}),
        "leader": record.get("leader"),
        "abstained": record.get("abstained", False),
        "abstain_reason": record.get("abstain_reason", ""),
        "caveats": record.get("caveats", []),
        "retired": record.get("retired"),
    }
    return {**body, "root": root(body)}


def _spec_version() -> int:
    from signet import __spec_version__

    return __spec_version__


def _submission(entry: dict[str, Any], manifest: dict[str, Any] | None) -> dict[str, Any]:
    out = {
        "hotkey": entry["hotkey"],
        "rejected": entry.get("rejected", False),
        "rejection_code": entry.get("rejection_code"),
        "rejection_detail": entry.get("rejection_detail", ""),
        "counted_parameters": entry.get("counted_parameters"),
        "s_translation": entry.get("s_translation"),
        "s_generalization": entry.get("s_generalization"),
        "s_total": entry.get("s_total"),
        "grounding_ratio_main": entry.get("grounding_ratio_main"),
        "grounding_ratio_canary": entry.get("grounding_ratio_canary"),
        "slices": entry.get("slices", {}),
        "gates": entry.get("gates", []),
        "per_clip": entry.get("per_clip", {}),
        "compute_seconds": entry.get("compute_seconds"),
        "video_seconds": entry.get("video_seconds"),
    }
    if manifest is not None:
        from signet.common.hashing import manifest_digest
        from signet.common.schemas import Manifest

        parsed = manifest if isinstance(manifest, Manifest) else Manifest.parse(manifest)
        out["executed"] = {
            "manifest_digest": manifest_digest(parsed),
            "provider": parsed.model.provider,
            "repo": parsed.model.repo,
            "revision": parsed.model.revision,
            "runtime": parsed.model.runtime,
            "entry": parsed.model.entry,
            "files_sha256": dict(parsed.model.files_sha256),
        }
    return out


def root(body: dict[str, Any]) -> str:
    """The bundle's content address: sha256 over its canonical form.

    ``root`` itself is excluded, so recomputing it over a published bundle is
    what a verifier does to detect any edit.
    """
    without_root = {k: v for k, v in body.items() if k != "root"}
    return hashlib.sha256(canonical_json(without_root)).hexdigest()


def verify(bundle: dict[str, Any]) -> list[str]:
    """Every internal inconsistency found. Empty means the bundle checks out.

    This re-derives rather than re-reads: composite scores from their
    components, emissions from the scores, rejection from the gates. A validator
    who published numbers that do not follow from their own evidence fails here,
    which is the point — nothing else in the subnet can catch that.
    """
    problems: list[str] = []

    if bundle.get("schema") != SCHEMA:
        problems.append(f"unknown bundle schema {bundle.get('schema')!r}")
    if (actual := root(bundle)) != bundle.get("root"):
        problems.append(f"root {bundle.get('root')} does not match contents ({actual})")

    commitment = bundle.get("corpus_commitment") or {}
    if len(commitment.get("clip_ids", [])) != commitment.get("n_clips"):
        problems.append("corpus commitment n_clips disagrees with its clip_ids")

    problems.extend(_check_scores(bundle))
    problems.extend(_check_emissions(bundle))
    return problems


def _check_scores(bundle: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    for entry in bundle.get("submissions", []):
        hotkey = entry.get("hotkey", "?")

        failed = [g for g in entry.get("gates", []) if not g.get("passed")]
        if failed and not entry.get("rejected"):
            problems.append(
                f"{hotkey}: gate {failed[0].get('name')} failed but the submission is not rejected"
            )
        if entry.get("rejected") and not entry.get("rejection_code"):
            problems.append(f"{hotkey}: rejected with no code")
        if entry.get("rejected") and (entry.get("s_total") or 0.0) != 0.0:
            problems.append(f"{hotkey}: rejected but carries s_total {entry.get('s_total')}")

        if entry.get("rejected"):
            continue

        parts = (entry.get("s_translation"), entry.get("s_generalization"))
        if any(p is None for p in parts) or entry.get("s_total") is None:
            problems.append(f"{hotkey}: scored but missing a component")
            continue
        expected = C.W_TRANSLATION * parts[0] + C.W_GENERALIZATION * parts[1]
        if abs(expected - entry["s_total"]) > _TOLERANCE:
            problems.append(
                f"{hotkey}: s_total {entry['s_total']:.6f} does not follow from its "
                f"components ({expected:.6f})"
            )
    return problems


def _check_emissions(bundle: dict[str, Any]) -> list[str]:
    from signet.scoring.emissions import compute_emissions

    class _Row:
        def __init__(self, hotkey: str, s_total: float, rejected: bool):
            self.hotkey, self.s_total, self.rejected = hotkey, s_total, rejected

    published = bundle.get("weights") or {}
    if bundle.get("abstained"):
        return [] if not published else ["abstained round published emission weights"]

    rows = [
        _Row(e["hotkey"], float(e.get("s_total") or 0.0), bool(e.get("rejected")))
        for e in bundle.get("submissions", [])
    ]
    if not rows:
        return []

    expected = compute_emissions(rows)
    problems: list[str] = []
    if set(expected) != set(published):
        problems.append(
            f"emission weights cover {sorted(published)}, expected {sorted(expected)}"
        )
        return problems
    for hotkey, weight in expected.items():
        if abs(weight - float(published[hotkey])) > _TOLERANCE:
            problems.append(
                f"{hotkey}: emission weight {published[hotkey]} does not follow from "
                f"the published scores ({weight})"
            )
    return problems
