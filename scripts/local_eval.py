"""Score your own model before you commit it.

A validator will not tell you why you are losing until a round has run, and a
rejected submission costs a whole round. This runs the same scoring the network
runs — same metrics, same derangement, same composite, same gates — over clips
you control.

What it cannot tell you is your real score. The network scores on private
footage under conditions absent from every public corpus, and the number you get
here on public data will be higher, probably much higher. What it *can* tell you
is whether your output is well-formed, whether your pose layout is right, and —
most usefully — what your grounding ratio looks like.

The grounding ratio is the one worth checking before you submit, because it is
the only gate that can reject a model which otherwise scores well. If your ratio
is near 1.0 on your own held-out data, it will not improve on the network's.

Input is a JSONL file in the same shape the validator's runner writes, plus a TSV of
references:

    clip_id  reference

Usage:
    python scripts/local_eval.py --predictions preds.jsonl --references refs.tsv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signet.common import constants as C  # noqa: E402
from signet.common.schemas import ClipPrediction, SchemaError  # noqa: E402
from signet.pose.layout import PoseLayoutError, validate_pose  # noqa: E402
from signet.scoring.grounding import deranged_references, grounding_ratio  # noqa: E402
from signet.scoring.metrics import normalise, score_all  # noqa: E402


def load_references(path: Path) -> dict[str, str]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not {"clip_id", "reference"} <= set(reader.fieldnames or []):
            raise SystemExit("references TSV needs clip_id and reference columns")
        return {r["clip_id"].strip(): r["reference"].strip() for r in reader}


def main() -> int:
    ap = argparse.ArgumentParser(description="Score a submission locally")
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--references", type=Path, required=True)
    ap.add_argument("--round-id", type=int, default=1,
                    help="seeds the derangement; any value works locally")
    ap.add_argument("--with-bleurt", action="store_true",
                    help="include BLEURT (downloads a checkpoint, needs torch)")
    args = ap.parse_args()

    references = load_references(args.references)

    predictions: dict[str, ClipPrediction] = {}
    problems: list[str] = []
    for lineno, line in enumerate(args.predictions.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            pred = ClipPrediction.parse_line(line)
        except SchemaError as exc:
            problems.append(f"line {lineno}: {exc.code} {exc.detail}")
            continue
        try:
            validate_pose(pred.pose)
        except PoseLayoutError as exc:
            problems.append(f"{pred.clip_id}: R11 {exc}")
            continue
        predictions[pred.clip_id] = pred

    print(f"parsed {len(predictions)} predictions against {len(references)} references")

    if problems:
        print(f"\n{len(problems)} malformed lines — a validator would reject this:")
        for problem in problems[:10]:
            print(f"  {problem}")
        return 1

    missing = set(references) - set(predictions)
    extra = set(predictions) - set(references)
    if missing or extra:
        # Clip coverage is exact on the network: one line per clip, no more.
        print(f"\nR12: {len(missing)} clips missing, {len(extra)} unexpected")
        for clip_id in sorted(missing)[:5]:
            print(f"  missing {clip_id}")
        return 1

    clip_ids = sorted(references)
    hypotheses = [predictions[c].translation for c in clip_ids]
    gold = [references[c] for c in clip_ids]

    true_scores = score_all(hypotheses, gold, with_bleurt=args.with_bleurt)
    deranged = deranged_references(gold, args.round_id, "local")
    floor = score_all(hypotheses, deranged, with_bleurt=args.with_bleurt)

    print(f"\n{'metric':10s} {'true':>8s} {'floor':>8s} {'ratio':>8s} {'norm':>8s}")
    print("-" * 46)
    for name in ("bleu", "chrf", "bleurt") if args.with_bleurt else ("bleu", "chrf"):
        true_value = true_scores.get(name)
        floor_value = floor.get(name)
        print(f"{name:10s} {true_value:8.2f} {floor_value:8.2f} "
              f"{grounding_ratio(true_value, floor_value):7.1f}x "
              f"{normalise(name, true_value):8.3f}")

    ratio = grounding_ratio(
        true_scores.get(C.GROUNDING_METRIC), floor.get(C.GROUNDING_METRIC)
    )
    print(f"\ngrounding ratio ({C.GROUNDING_METRIC}): {ratio:.2f}x "
          f"(network floor is {C.MIN_CANARY_GROUNDING_RATIO} on the canary slice)")

    if ratio < C.MIN_CANARY_GROUNDING_RATIO:
        print(
            "\nBelow the floor on your own data. Your English is in the right\n"
            "register but is not derived from the video — a validator would\n"
            "reject this as R14 however well it scores on BLEU."
        )
        return 1

    print(
        "\nWell-formed, and grounded on this data. The network scores on private\n"
        "footage under harder conditions, so expect materially lower numbers there."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
