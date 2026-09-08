"""Run one full validator round without a chain, from a manifests file.

Everything a mainnet round does except reading commitments and setting
weights: draw from the corpus, stage clips, extract reference keypoints, and
for each submission fetch weights, pull the image, count parameters by
traversal, run the determinism fixture, execute in the sandbox, parse, score,
gate — then publish the record. The corpus can be public data
(``scripts/pool_from_public_corpora.py``); the record's ``kind`` says so.

Usage:
    python scripts/rehearse_round.py --manifests state/rehearsal/manifests.json \\
        --round-id 1 [--no-bleurt] [--bootstrap-history]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signet.audit import bundle as audit_bundle  # noqa: E402
from signet.common.schemas import Manifest  # noqa: E402
from signet.holdout.corpus import Corpus  # noqa: E402
from signet.scoring.emissions import undistributed  # noqa: E402
from signet.validator.executor import ContainerExecutor  # noqa: E402
from signet.validator.round import RoundRunner  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", type=Path, required=True, help="JSON list of manifest objects")
    ap.add_argument("--round-id", type=int, required=True)
    ap.add_argument("--corpus-index", type=Path, default=Path("state/corpus/index.json"))
    ap.add_argument("--corpus-history", type=Path, default=Path("state/corpus/history.json"))
    ap.add_argument("--clips-root", type=Path, default=Path("state/corpus/clips"))
    ap.add_argument("--workdir", type=Path, default=Path("state"))
    ap.add_argument("--records-dir", type=Path, default=Path("state/records"))
    ap.add_argument("--kind", default="public-data-rehearsal")
    ap.add_argument("--no-bleurt", action="store_true")
    ap.add_argument("--bootstrap-history", action="store_true")
    ap.add_argument("--previous-leader", default=None)
    ap.add_argument("--runtime-image", default=None,
                    help="run this image instead of the profile's pinned digest "
                         "(for a validator testing a locally built runtime)")
    args = ap.parse_args()

    manifests = {}
    for obj in json.loads(args.manifests.read_text(encoding="utf-8")):
        m = Manifest.parse(obj)
        manifests[m.hotkey] = m
    print(f"{len(manifests)} submissions", flush=True)

    corpus = Corpus.load(args.corpus_index, args.corpus_history, bootstrap_history=args.bootstrap_history)
    from signet.common import constants as C
    from signet.validator.executor import SandboxConfig

    overrides = ({p: args.runtime_image for p in C.RUNTIME_PROFILES}
                 if args.runtime_image else {})
    executor = ContainerExecutor(SandboxConfig(image_overrides=overrides))
    runner = RoundRunner(corpus=corpus, executor=executor, workdir=args.workdir,
                         clips_root=args.clips_root, with_bleurt=not args.no_bleurt)
    result = runner.run(args.round_id, manifests, args.previous_leader)
    corpus.save_history(args.corpus_history)

    record = result.to_dict()
    record["kind"] = args.kind
    record["caveats"] = [
        "Scored on public data; every clip and reference is "
        "downloadable, so this round measures the pipeline, not resistance to memorisation.",
        "The canary slice is footage from videos disjoint from the conversational slice, "
        "not conditions absent from public corpora; generalization is not meaningfully measured.",
    ]
    args.records_dir.mkdir(parents=True, exist_ok=True)
    path = args.records_dir / f"round_{args.round_id:06d}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")

    # The rehearsal publishes a bundle for the same reason the validator does:
    # an audit path that only mainnet exercises is one nobody has ever checked.
    bundle = audit_bundle.build(record, manifests=manifests)
    bundle_path = args.records_dir / f"round_{args.round_id:06d}.bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2, sort_keys=True), encoding="utf-8")
    problems = audit_bundle.verify(bundle)

    print(f"\n{'hotkey':48s} {'S_total':>8s} {'G_canary':>9s} {'params':>14s}  verdict")
    for s in result.scores:
        verdict = f"REJECTED {s.rejection_code}: {s.rejection_detail[:60]}" if s.rejected else "scored"
        params = f"{s.counted_parameters:,}" if s.counted_parameters else "-"
        print(f"{s.hotkey[:47]:48s} {s.s_total:8.4f} {s.grounding_ratio_canary:8.2f}x {params:>14s}  {verdict}")
        for g in s.gates:
            print(f"    {'PASS' if g.passed else 'FAIL'} {g.name:24s} {g.detail[:80]}")
    print(f"\nleader: {result.leader}   weights: {result.weights}   burned: {undistributed(result.weights):.4f}")
    print(f"record: {path}")
    print(f"bundle: {bundle_path}  root {bundle['root']}")
    print(f"        {'verifies' if not problems else 'DOES NOT VERIFY: ' + '; '.join(problems)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
