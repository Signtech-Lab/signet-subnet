#!/usr/bin/env python3
"""Derive an architecture spec from a reference checkpoint.

    signet owner spec --weights ./my-new-arch.safetensors \\
        --id my-new-arch-v1 --description "what it is"

Writes ``<id>.json`` (every tensor name and shape the checkpoint has) into the
package's architecture directory, or into --out-dir. The spec is read from the
checkpoint rather than written by hand so that it cannot disagree with the model
the network loads. Commit the file and list the id in the API's settings to
accept submissions for it. A new architecture also needs model code and a
runtime (signet.evaluation.inference.RUNTIMES). The launch architecture's spec
is derived from its model code instead (signet.model.translator.spec), and a
test checks the shipped file against it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.submission.architecture import (  # noqa: E402
    SPEC_DIR,
    SpecError,
    spec_from_layout,
    write_spec,
)
from signet.submission.safetensors import SafetensorsError, read_layout  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--id", dest="spec_id", required=True)
    parser.add_argument("--description", required=True)
    parser.add_argument("--out-dir", type=Path, default=SPEC_DIR)
    parser.add_argument("--force", action="store_true", help="overwrite an existing spec")
    args = parser.parse_args()

    try:
        layout = read_layout(args.weights)
        spec = spec_from_layout(args.spec_id, args.description, layout)
    except (SafetensorsError, SpecError, OSError) as exc:
        raise SystemExit(str(exc)) from None
    target = args.out_dir / f"{spec.id}.json"
    if target.exists() and not args.force:
        raise SystemExit(f"{target} exists; a published spec is never edited. Use a new id")
    path = write_spec(spec, args.out_dir)
    print(f"wrote {path}")
    print(f"  {len(spec.tensors)} tensors, {spec.parameters:,} parameters, "
          f"dtypes in the checkpoint {sorted(layout.dtypes)}")
    print(f"  sha256 {spec.sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
