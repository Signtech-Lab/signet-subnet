#!/usr/bin/env python3
"""Check a weights file the way the API will, without paying or uploading.

    signet miner check --weights ./model.safetensors

Reads only the file's header: tensor names and shapes against the architecture,
dtypes, size and parameter count against the current round's limits. Exits
non-zero if the API would reject it.

With --offline the check uses this package's published architecture spec and
skips the round limits, which only the API knows.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.submission import miner_flow as F  # noqa: E402
from signet.submission.architecture import published_specs  # noqa: E402
from signet.submission.checks import Limits  # noqa: E402
from signet.submission.client import DEFAULT_API_URL, ApiClient, ApiError  # noqa: E402
from signet.submission.safetensors import FLOAT_DTYPES  # noqa: E402
from signet.submission.settings import SubmissionSettings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--architecture", help="architecture id; optional when only one applies")
    parser.add_argument("--offline", action="store_true",
                        help="check against the packaged spec only, without asking the API")
    parser.add_argument("--api-url", default=os.environ.get("SIGNET_API_URL", DEFAULT_API_URL))
    args = parser.parse_args()

    try:
        if args.offline:
            specs = published_specs()
            if not specs:
                raise F.Refused("this install publishes no architecture spec yet")
            arch = args.architecture or (next(iter(specs)) if len(specs) == 1 else None)
            if arch not in specs:
                raise F.Refused(f"pass --architecture, one of {sorted(specs)}")
            spec = specs[arch]
            limits = Limits(frozenset(FLOAT_DTYPES), 1 << 62, 1 << 62)
            print("offline: round limits are not checked")
        else:
            with ApiClient(args.api_url) as api:
                current = api.round_current()
                settings = SubmissionSettings.from_dict(current["settings"])
                arch = F.choose_architecture(args.architecture, settings)
                spec = F.fetch_spec(api, arch)
                limits = Limits.from_settings(settings)
                print(f"round {current['round_id']}, closes {current['closes_at']}")
        result = F.check_file(args.weights, spec, limits)
    except (F.Refused, ApiError) as exc:
        raise SystemExit(str(exc)) from None

    print(f"architecture {spec.id} (spec {spec.sha256[:12]}, {spec.parameters:,} parameters)")
    if result.layout is not None:
        layout = result.layout
        print(f"file         {layout.file_size:,} bytes, {len(layout.tensors)} tensors, "
              f"{layout.parameters:,} parameters, dtypes {sorted(layout.dtypes)}")
    if result.ok:
        print("ok: the API would accept this file's header")
        return 0
    for finding in result.findings:
        print(f"[{finding.code}] {finding.message}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
