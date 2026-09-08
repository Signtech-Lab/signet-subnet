"""Logging setup.

A round is long and mostly unattended, so the log is the primary record of what
a validator did. Timestamps are UTC and absolute rather than relative, because
the question an operator asks afterwards is always "what was running when the
host fell over", and that has to line up with system logs.
"""

from __future__ import annotations

import logging
import sys

FORMAT = "%(asctime)s %(levelname)-7s %(name)-28s %(message)s"
DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(FORMAT, datefmt=DATE_FORMAT))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # These are chatty at INFO and say nothing about what this subnet is doing.
    for noisy in ("urllib3", "filelock", "huggingface_hub", "websockets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
