#!/usr/bin/env python3
"""Turn videos into the architecture's input features, for training.

    signet miner features --videos ./videos --out ./features --workers 8
    signet miner features --list videos.txt --out ./features

Runs exactly what validators run on a round's clips (signet.features): the same
MediaPipe and DINOv2 files, the same crops, float16 output. One
``<video stem>.safetensors`` per video in --out; a video already extracted
(same video bytes) is skipped, so an interrupted run resumes. Needs
`signet validator extractors` first (into --extractors). Each worker holds its
own landmarkers and DINOv2 models; with a GPU, workers share it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--videos", type=Path, help="a directory of videos (searched recursively)")
    source.add_argument("--list", type=Path, help="a file with one video path per line")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extractors", type=Path, default=Path("./state/extractors"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if present)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.videos:
        videos = sorted(p for p in args.videos.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    else:
        videos = [Path(line.strip()) for line in args.list.read_text().splitlines() if line.strip()]
    if not videos:
        print("no videos found", file=sys.stderr)
        return 1
    stems = [v.stem for v in videos]
    if len(set(stems)) != len(stems):
        print("two videos share a file name; features are named by it", file=sys.stderr)
        return 1
    pairs = [(v, args.out / f"{v.stem}.safetensors") for v in videos]
    from signet.features.extract import extract_files

    failed = 0
    for done, (video, error) in enumerate(extract_files(
            pairs, args.extractors, device=args.device, workers=args.workers), 1):
        if error:
            failed += 1
            logging.warning("%s: %s", video, error)
        if done % 50 == 0 or done == len(pairs):
            logging.info("%d of %d videos (%d failed)", done, len(pairs), failed)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
