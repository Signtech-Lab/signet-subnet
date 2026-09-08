"""Check a published round bundle. Needs nothing but the bundle.

This is the script a miner runs when they think they were scored wrongly, and
the script anyone runs before believing a leaderboard. It talks to no server,
needs no credentials, and does not trust the validator that produced the file:
every number is re-derived from the evidence beside it.

    python3 scripts/verify_audit_bundle.py round_000004.bundle.json

To check a reference that has since been disclosed — clips rotate out of the
pool eventually, and that is when the corpus commitment becomes checkable:

    python3 scripts/verify_audit_bundle.py bundle.json \\
        --disclose clip_id="the certified English translation" \\
        --proof proof.json

Exit status is 0 when the bundle is internally consistent, 1 when it is not.
A non-zero exit is a claim that the published round does not follow from its own
evidence, which is worth taking to the operator with the output attached.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signet.audit import bundle as B  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--disclose", metavar="CLIP_ID=REFERENCE", default=None,
                    help="check a disclosed reference against the corpus commitment")
    ap.add_argument("--proof", type=Path, default=None,
                    help="inclusion proof JSON for --disclose")
    args = ap.parse_args()

    data = json.loads(args.bundle.read_text(encoding="utf-8"))

    print(f"bundle    {args.bundle.name}")
    print(f"schema    {data.get('schema')}")
    print(f"round     {data.get('round_id')}  kind={data.get('kind')}  spec={data.get('spec_version')}")
    print(f"root      {data.get('root')}")
    recomputed = B.root(data)
    print(f"recomputed{'  ' + recomputed}  {'match' if recomputed == data.get('root') else 'MISMATCH'}")

    commitment = data.get("corpus_commitment") or {}
    print(f"corpus    {commitment.get('n_clips')} references committed under "
          f"{str(commitment.get('root'))[:24]}...")

    environment = data.get("scoring_environment") or {}
    if environment:
        bleurt = environment.get("bleurt") or {}
        print(f"scored by python {environment.get('python')} / sacrebleu "
              f"{environment.get('sacrebleu')} / torch {bleurt.get('torch', 'n/a')}")
        print(f"          scoring source {str(environment.get('scoring_source_sha256'))[:24]}...")

    print()
    for entry in data.get("submissions", []):
        verdict = entry.get("rejection_code") or f"scored {entry.get('s_total')}"
        print(f"  {entry.get('hotkey', '?')[:24]:26} {verdict}")

    problems = B.verify(data)
    print()
    if problems:
        print(f"FAILED — {len(problems)} inconsistency(ies):", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
    else:
        print("OK — every score follows from its components, every weight from the scores,")
        print("     every rejection from a failed gate, and the root from the contents.")

    if args.disclose:
        clip_id, _, reference = args.disclose.partition("=")
        if not args.proof:
            print("--disclose needs --proof", file=sys.stderr)
            return 1
        path = json.loads(args.proof.read_text(encoding="utf-8"))["path"]
        ok = B.verify_disclosure(commitment, clip_id, reference, path)
        print(f"\ndisclosure {clip_id}: "
              f"{'committed by this round' if ok else 'NOT THE COMMITTED REFERENCE'}")
        if not ok:
            return 1

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
