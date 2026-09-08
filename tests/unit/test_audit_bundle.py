"""A bundle is only evidence if tampering with it fails.

Every test here is an attack. The threat model is a validator who wants to
publish a round that looks right and pays the wrong person: inflating a score,
nudging an emission weight, scoring a rejected submission, or deciding the
references after seeing the outputs. None of those are caught by the round
record, which is simply a file of assertions.

So each test performs the edit and asserts verification fails. A test here that
passes while the edit succeeds would mean the bundle proves nothing.
"""

from __future__ import annotations

import copy

import pytest

from signet.audit import bundle as B
from signet.audit import merkle
from signet.common import constants as C

REFERENCES = {f"clip_{i:03d}": f"a reference sentence number {i}" for i in range(7)}


def record(**overrides):
    base = {
        "round_id": 42,
        "kind": "test",
        "scoring_environment": {"schema": "signet-scoring-environment/1"},
        "submissions": [
            {
                "hotkey": "5Alice" + "0" * 42,
                "rejected": False,
                "rejection_code": None,
                "s_translation": 0.4,
                "s_generalization": 0.2,
                "s_total": C.W_TRANSLATION * 0.4 + C.W_GENERALIZATION * 0.2,
                "gates": [{"name": "determinism", "passed": True, "code": None}],
                "per_clip": {"clip_000": 0.5},
            },
            {
                "hotkey": "5Bob" + "0" * 44,
                "rejected": True,
                "rejection_code": "R14",
                "s_total": 0.0,
                "gates": [{"name": "grounding", "passed": False, "code": "R14"}],
            },
        ],
    }
    base.update(overrides)
    return base


def built(rec=None, refs=None):
    from signet.scoring.emissions import compute_emissions

    rec = rec or record()

    class Row:
        def __init__(self, e):
            self.hotkey = e["hotkey"]
            self.s_total = float(e.get("s_total") or 0.0)
            self.rejected = bool(e.get("rejected"))

    rec = copy.deepcopy(rec)
    rec["weights"] = compute_emissions([Row(e) for e in rec["submissions"]])
    return B.build(rec, refs or REFERENCES)


# -- the bundle is honest about itself --------------------------------------


def test_a_clean_bundle_verifies():
    assert B.verify(built()) == []


def test_the_bundle_never_contains_a_reference():
    """The corpus is the asset. A bundle that leaks it is worse than no bundle."""
    import json

    text = json.dumps(built())
    for reference in REFERENCES.values():
        assert reference not in text


# -- tampering with the published numbers -----------------------------------


def test_editing_any_field_breaks_the_root():
    b = built()
    b["round_id"] = 43
    assert any("root" in p for p in B.verify(b))


def test_inflating_a_score_is_caught():
    """The composite must follow from its own components."""
    b = built()
    b["submissions"][0]["s_total"] = 0.99
    b["root"] = B.root(b)  # a careful attacker recomputes the root
    problems = B.verify(b)
    assert any("does not follow from its components" in p for p in problems), problems


def test_paying_the_wrong_miner_is_caught():
    b = built()
    hotkey = b["submissions"][0]["hotkey"]
    b["weights"][hotkey] = float(b["weights"][hotkey]) + 0.2
    b["root"] = B.root(b)
    problems = B.verify(b)
    assert any("does not follow from the published scores" in p for p in problems), problems


def test_scoring_a_rejected_submission_is_caught():
    b = built()
    b["submissions"][1]["s_total"] = 0.5
    b["root"] = B.root(b)
    assert any("rejected but carries s_total" in p for p in B.verify(b))


def test_a_failed_gate_that_did_not_reject_is_caught():
    b = built()
    b["submissions"][1]["rejected"] = False
    b["root"] = B.root(b)
    assert any("failed but the submission is not rejected" in p for p in B.verify(b))


def test_an_abstained_round_may_not_pay_anyone():
    b = built()
    b["abstained"] = True
    b["root"] = B.root(b)
    assert any("abstained" in p for p in B.verify(b))


# -- tampering with the corpus commitment -----------------------------------


def test_a_substituted_reference_fails_its_proof():
    b = built()
    proof = B.inclusion_proof(REFERENCES, "clip_003")
    assert B.verify_disclosure(b["corpus_commitment"], "clip_003", REFERENCES["clip_003"], proof["path"])
    assert not B.verify_disclosure(b["corpus_commitment"], "clip_003", "something else", proof["path"])


def test_a_reference_cannot_be_moved_to_another_clip():
    """The clip id is bound into the leaf, so a validator cannot swap which clip
    an easy reference belonged to after seeing which clips scored badly."""
    b = built()
    proof = B.inclusion_proof(REFERENCES, "clip_003")
    assert not B.verify_disclosure(
        b["corpus_commitment"], "clip_004", REFERENCES["clip_003"], proof["path"]
    )


def test_changing_the_reference_set_changes_the_root():
    a = built()
    other = dict(REFERENCES)
    other["clip_003"] = "a reference the round did not use"
    b = built(refs=other)
    assert a["corpus_commitment"]["root"] != b["corpus_commitment"]["root"]


# -- the tree itself ---------------------------------------------------------


def test_odd_leaves_are_promoted_not_duplicated():
    """Duplicating a final leaf lets two different sets share a root, which is
    precisely the ambiguity a commitment exists to remove."""
    three = [merkle.leaf_hash(b"a"), merkle.leaf_hash(b"b"), merkle.leaf_hash(b"c")]
    four = three + [merkle.leaf_hash(b"c")]
    assert merkle.root(three) != merkle.root(four)


def test_an_interior_node_cannot_be_passed_off_as_a_leaf():
    """Without domain separation between leaves and nodes, a subtree hash can be
    presented as committed data that was never committed."""
    leaves = [merkle.leaf_hash(bytes([i])) for i in range(4)]
    levels_root = merkle.root(leaves)
    interior = merkle.leaf_hash(leaves[0] + leaves[1])
    assert interior != levels_root
    assert not merkle.verify(interior, [], levels_root)


def test_proof_verifies_at_every_index_including_promoted_tails():
    for n in (1, 2, 3, 5, 8, 13):
        leaves = [merkle.leaf_hash(bytes([i])) for i in range(n)]
        expected = merkle.root(leaves)
        for i in range(n):
            assert merkle.verify(leaves[i], merkle.proof(leaves, i), expected), (n, i)


def test_a_proof_from_one_tree_does_not_verify_against_another():
    a = [merkle.leaf_hash(bytes([i])) for i in range(6)]
    b = [merkle.leaf_hash(bytes([i + 100])) for i in range(6)]
    assert not merkle.verify(a[2], merkle.proof(a, 2), merkle.root(b))


def test_empty_commitments_are_refused():
    with pytest.raises(ValueError):
        B.corpus_commitment({})
    with pytest.raises(ValueError):
        merkle.root([])
