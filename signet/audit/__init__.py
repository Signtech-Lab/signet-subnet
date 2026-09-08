"""Third-party verifiable evidence for a scored round.

`bundle` packages a round so someone with no access to the corpus, no trust in
the validator, and no cooperation from anyone can still check that the published
numbers follow from the published evidence. `merkle` is the commitment that lets
it do that without disclosing the held-out references.
"""

from __future__ import annotations

__all__ = ["bundle", "merkle"]
