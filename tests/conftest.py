"""Shared test configuration.

The repo root is put on the path so tests can import both ``signet`` and
``neurons`` without an editable install, which keeps ``make test`` working in a
clean checkout.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
