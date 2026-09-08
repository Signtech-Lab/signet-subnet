#!/usr/bin/env bash
# Fetch the MediaPipe Holistic bundle.
#
# A validator needs it to extract the reference keypoints the pose metric scores
# against. A miner's container needs it baked in at build time, because the
# container runs with no network and cannot fetch it on first use.
set -euo pipefail
DEST="${1:-$(dirname "$0")/../models}"
# Pinned to a versioned path and a digest: two validators fetching on different
# days must hold the same detector, or their reference keypoints diverge.
URL="https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task"
SHA256="e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"

mkdir -p "$DEST"
if [ -s "$DEST/holistic_landmarker.task" ]; then
  echo "already present: $DEST/holistic_landmarker.task"
  exit 0
fi
curl -fL --retry 3 -o "$DEST/holistic_landmarker.task" "$URL"
echo "$SHA256  $DEST/holistic_landmarker.task" | sha256sum -c - >/dev/null \
  || { echo "holistic_landmarker.task digest mismatch; refusing to keep it" >&2; rm -f "$DEST/holistic_landmarker.task"; exit 1; }
echo "fetched $(du -h "$DEST/holistic_landmarker.task" | cut -f1) -> $DEST/holistic_landmarker.task"
