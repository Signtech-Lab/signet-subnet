#!/usr/bin/env python3
"""Download MetricX-24 and write it as the directory validators score with.

    signet validator metricx --dest ./state/metricx

Google publishes MetricX-24 as pickle files only. This reads them with
`torch.load(weights_only=True)` (which refuses anything but tensors) and writes
`model.safetensors`, its config and the mT5 tokenizer to --dest (use an empty
directory), then prints every file's SHA-256. That map is what the owner pastes
into the `metricx_files_sha256` setting on the dashboard's owner page; a
validator refuses to score a round with a directory that differs from that
round's pins in any file. The checkpoint and tokenizer default to the ones in
the settings in force now (`--offline`: the package defaults).

Needs torch, transformers and sentencepiece, about 26 GB of disk for the XXL
checkpoint plus the same again for the download cache, and as much free RAM.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signet.common import constants as C  # noqa: E402
from signet.submission.client import DEFAULT_API_URL, ApiClient, ApiError  # noqa: E402


def current_settings(api_url: str) -> dict:
    """The MetricX settings in force now, from the owner's API."""
    try:
        with ApiClient(api_url, timeout=30.0) as api:
            current = api.settings().get("current") or {}
    except ApiError as exc:
        raise SystemExit(f"could not read the settings from {api_url}: {exc} "
                         "(--offline uses the package defaults)") from None
    return current.get("settings") or {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, default=Path("./state/metricx"))
    parser.add_argument("--checkpoint", help="default: the metricx_checkpoint setting")
    parser.add_argument("--tokenizer", help="default: the metricx_tokenizer setting")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face download cache")
    parser.add_argument("--offline", action="store_true",
                        help="use the package defaults instead of asking the API")
    parser.add_argument("--api-url", default=os.environ.get("SIGNET_API_URL", DEFAULT_API_URL))
    args = parser.parse_args()

    settings = {} if args.offline else current_settings(args.api_url)
    checkpoint = args.checkpoint or settings.get("metricx_checkpoint", C.METRICX_CHECKPOINT)
    tokenizer = args.tokenizer or settings.get("metricx_tokenizer", C.METRICX_TOKENIZER)
    pinned = settings.get("metricx_files_sha256", C.METRICX_FILES_SHA256) or {}

    from signet.evaluation.metricx import convert

    print(f"checkpoint {checkpoint}, tokenizer {tokenizer}")
    pins = convert(args.dest, checkpoint=checkpoint, tokenizer=tokenizer,
                   cache_dir=args.cache_dir)
    print(json.dumps(pins, indent=1))
    if not pinned:
        print("MetricX is not pinned yet: the owner pastes \"files\" above into the "
              "metricx_files_sha256 setting on the dashboard's owner page")
    elif pins["files"] == pinned:
        print("matches the pinned MetricX")
    else:
        print("does NOT match the pinned MetricX: check --checkpoint, that --dest was empty, "
              "and your library versions")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
