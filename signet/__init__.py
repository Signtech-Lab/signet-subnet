"""Signet: the sign-language translation subnet.

Miners fine-tune one fixed ASL-to-English architecture and submit a weights
file to the owner's API each day. Validators run every model of the day on
that round's clips, score the English, and set weights to the winner. Nothing
is served by a miner, and no miner code ever runs.

Modules, light to heavy (``tests/unit/test_layering.py`` keeps the light ones
free of torch, MediaPipe and OpenCV):

    common      constants, hashing, chain access, logging.
    submission  weights-file checks, architecture specs, owner settings, the
                API protocol and the miner's submit flow.
    evaldata    a validator's sync of each round's models and evaluation clips.
    evaluation  scoring a synced round: duplicates, inference, metrics, the winner.
    model       the architecture, optional starting weights, the reference trainer.
    features    video -> the architecture's input features (MediaPipe, DINOv2).
"""

from __future__ import annotations

#: Package version. Cosmetic; not consensus-relevant.
__version__ = "0.1.0"

#: Consensus version, sent as the weights' version key. Every validator must
#: agree on it. Bumping it signals an incompatible change to the architecture,
#: the features or the scoring, and requires a coordinated network upgrade.
#: 9: fixed architecture, validator-side features, MetricX-24 + chrF scoring.
__spec_version__ = 9

__all__ = ["__version__", "__spec_version__"]
