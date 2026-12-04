#!/usr/bin/env python3
"""Build starting weights for signet-shubert-byt5-v1 (optional).

    signet miner init --out ./init.safetensors

Downloads SHuBERT's pretrained encoder (MIT) and ByT5-Base (Apache-2.0) at
pinned revisions, checks their SHA-256, and puts them into the architecture's
exact layout (signet.model.pretrained); the adapter between them is initialised
from a fixed seed, so the output is the same bytes for everyone. Fine-tune it
with `signet miner train --init`. Validators never need this file. About 5 GB
of downloads and 3 GB written.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("./init.safetensors"),
                        help="where to write the weights (default ./init.safetensors)")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face download cache")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from signet.model import pretrained

    try:
        shubert, byt5 = pretrained.fetch(args.cache_dir)
        info = pretrained.build(shubert, byt5, args.out)
    except pretrained.PretrainedError as exc:
        print(f"init: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
