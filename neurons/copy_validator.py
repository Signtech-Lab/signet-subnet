#!/usr/bin/env python3
"""Set weights from the owner's published round decisions, without scoring.

    signet validator copy --netuid <n> --api-hotkey <ss58> \\
        --wallet.name <coldkey> --wallet.hotkey <hotkey>

For validators that do not run the evaluation (no GPU, no MetricX, no models).
Every pass it fetches the newest round decision from the owner's API, checks
the API hotkey's signature over it, and sets the same weights a scoring
validator sets for that round: the winner gets 1 - burn_rate and the round's
burn UID the rest, and nothing is set unless that UID is the subnet owner's on
chain (checked here, not by the API). Needs only the base install
and a validator permit. See signet.evaldata.decision and docs/validator.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurons.validator import copy_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(copy_main())
