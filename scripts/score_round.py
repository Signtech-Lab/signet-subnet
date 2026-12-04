#!/usr/bin/env python3
"""Evaluate one synced round: run every model, score it, pick the winner.

    signet validator score --round 12
    signet validator score --round 12 --metricx-dir ./state/metricx \\
        --extractors-dir ./state/extractors

Reads what `signet validator sync` wrote under --state-dir/rounds/<round>/, runs
each model on the round's clips within the per-model time limit, scores the
English with MetricX-24 and chrF, all with the round's settings as the API
signed them, and writes result.json beside the round's
data. Prints each model's score, the winner, and the round's weights (the
winner's share and the burn UID's). The result holds translations of private
clips: keep it out of anything public.

Exits 2 when this validator cannot evaluate the round as the network does (not
synced, MetricX not the pinned files, no runtime): abstain.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Before anything can start CUDA: deterministic cuBLAS needs it set first.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.evaldata.sync import RoundFiles  # noqa: E402
from signet.evaluation.round import EvaluationError, evaluate_round, write_result  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--round", type=int, dest="round_id", required=True)
    parser.add_argument("--state-dir", type=Path, default=Path("./state/eval"),
                        help="where `signet validator sync` writes rounds (default ./state/eval)")
    parser.add_argument("--metricx-dir", type=Path, default=Path("./state/metricx"),
                        help="the converted MetricX (default ./state/metricx)")
    parser.add_argument("--extractors-dir", type=Path, default=Path("./state/extractors"),
                        help="the feature extractor files (`signet validator extractors`)")
    parser.add_argument("--device", default=None,
                        help="device for the models and MetricX (default cuda; anything else "
                             "will not match other validators)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.environ["SIGNET_EXTRACTORS_DIR"] = str(args.extractors_dir)
    if args.device:
        os.environ["SIGNET_DEVICE"] = args.device

    def metricx_check(policy):
        from signet.evaluation.metricx import check_pins

        check_pins(args.metricx_dir, policy.metricx_files_sha256)

    def metricx(policy):
        from signet.evaluation.metricx import MetricX

        # The files were checked against the round's pins before the first model ran.
        return MetricX.load(args.metricx_dir, device=args.device, verify=False,
                            max_input_tokens=policy.metricx_max_input_tokens)

    files = RoundFiles(args.state_dir, args.round_id)
    try:
        result = evaluate_round(files, metricx_loader=metricx, metricx_check=metricx_check)
    except EvaluationError as exc:
        print(f"round {args.round_id}: cannot evaluate: {exc}", file=sys.stderr)
        return 2
    path = write_result(files, result)

    for entry in result.entries:
        mark = "*" if entry.hotkey == result.winner else " "
        score = f"{entry.score:7.2f}" if entry.score is not None else "      -"
        print(f"{mark} {entry.hotkey}  {score}  {entry.status}"
              + (f"  ({entry.reason})" if entry.reason else ""))
    if result.void:
        print("void round: no evaluation data was released; keep the previous weights")
    elif result.winner:
        print(f"winner {result.winner}: weight {1 - result.burn_rate:g}; "
              f"UID {result.burn_uid}: weight {result.burn_rate:g}")
    else:
        print(f"no winner: UID {result.burn_uid} gets all the weight")
    print(f"written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
