"""Signet — the sign-language translation subnet.

Miners train sign-language translation models and publish frozen artifacts.
Validators fetch those artifacts, execute them offline on private held-out
footage with networking disabled, score the English they produce, and set
weights on-chain. Nothing is served by a miner at scoring time.

Module layering, enforced by ``tests/unit/test_layering.py``:

    common     protocol constants, schemas, hashing, commitments. Depends on nothing.
    pose       a keypoint extractor the runtime ships; not a scored output.
    scoring    metrics, gates, aggregation, emissions. Pure functions over schemas.
    holdout    private corpus selection and rotation.
    validator  fetch, verify, execute, score, set weights.
    miner      build and commit a submission.

``common``, ``scoring`` and ``miner`` import no heavy tensor or vision stack, so
a miner can build and commit a submission, and anyone can re-score a published
round, without installing torch or MediaPipe.
"""

from __future__ import annotations

#: Package version. Cosmetic; not consensus-relevant.
__version__ = "0.1.0"

#: Consensus version. Every neuron that participates in a round must agree on
#: this. Bumping it signals an incompatible change to the submission contract,
#: the scoring specification, or the commitment payload grammar, and requires a
#: coordinated network upgrade.
__spec_version__ = 6

__all__ = ["__version__", "__spec_version__"]
