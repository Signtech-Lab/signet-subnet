#!/usr/bin/env python3
"""Download and pin the feature extractors every validator and miner runs.

    signet validator extractors --dest ./state/extractors

Fetches MediaPipe's pose, hand and face landmarkers (Google, Apache-2.0) and
SHuBERT's DINOv2 face and hand extractors (MIT), checks each download against
its pinned SHA-256, converts the DINOv2 training pickles to safetensors without
running anything in them, and checks every file written against
FEATURE_FILES_SHA256. Feature extraction refuses any other files. About 250 MB.
MediaPipe needs the system's EGL libraries (Debian/Ubuntu: apt install libegl1 libgles2).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.features import assets  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, default=Path("./state/extractors"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        written = assets.setup(args.dest)
        print(json.dumps(written, indent=1))
        assets.check(args.dest)
    except assets.AssetError as exc:
        print(f"extractors: {exc}", file=sys.stderr)
        return 1
    print(f"extractors ready in {args.dest} and match the pins")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
