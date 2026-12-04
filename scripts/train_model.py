#!/usr/bin/env python3
"""Fine-tune the network's architecture on extracted features.

    signet miner train --init init.safetensors --features ./features \\
        --train train.jsonl --dev dev.jsonl --out model.safetensors

Manifests are JSON lines, {"id": ..., "text": ...}; features/<id>.safetensors
comes from `signet miner features`. Writes the best model on the dev set (chrF
of greedy decodes, as validators decode) in the architecture's exact layout:
check it with `signet miner check` and submit it with `signet miner submit`.
This is a reference trainer; any trainer that produces the same tensors works.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.model.recipe import TrainConfig, read_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--init", type=Path, required=True, help="weights to start from (`signet miner init` builds some)")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default=None)
    for f in fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(flag, type=type(f.default), default=f.default)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = TrainConfig(**{f.name: getattr(args, f.name) for f in fields(TrainConfig)})
    from signet.model.training import train

    best = train(args.init, args.out, args.features, read_manifest(args.train),
                 read_manifest(args.dev), cfg, device=args.device)
    print(f"best dev chrF {best:.2f}; weights in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
