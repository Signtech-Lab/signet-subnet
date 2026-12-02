"""Uploading the weights file with the credential the API granted.

The credential is a Cloudflare R2 temporary key scoped to one object key, so
this can write exactly the file the API expects and nothing else. Files above
the multipart threshold go up in parts; R2 allows at most 10,000 parts, so the
part size grows with the file.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from signet.submission.protocol import UploadGrant

_MIB = 1 << 20
MAX_PARTS = 10_000
MIN_PART = 64 * _MIB


def part_size(size_bytes: int) -> int:
    """A part size that keeps the upload under R2's part-count limit."""
    needed = math.ceil(size_bytes / (MAX_PARTS - 100))
    return max(MIN_PART, math.ceil(needed / _MIB) * _MIB)


def _client(grant: UploadGrant):
    try:
        import boto3
        from botocore.config import Config
    except ImportError:
        raise SystemExit("boto3 is needed to upload: pip install 'signet-subnet[r2]'") from None

    options = {"signature_version": "s3v4", "retries": {"max_attempts": 8, "mode": "standard"}}
    try:
        # boto3 1.36 began sending CRC checksums on every upload by default.
        # Asking only when an operation requires one keeps uploads working
        # against S3-compatible stores that lag the AWS default.
        config = Config(**options, request_checksum_calculation="when_required",
                        response_checksum_validation="when_required")
    except TypeError:
        config = Config(**options)
    return boto3.client(
        "s3",
        endpoint_url=grant.endpoint,
        aws_access_key_id=grant.access_key_id,
        aws_secret_access_key=grant.secret_access_key,
        aws_session_token=grant.session_token,
        region_name="auto",
        config=config,
    )


def upload_weights(
    path: str | Path, grant: UploadGrant, *, progress: Callable[[int], None] | None = None
) -> None:
    from boto3.s3.transfer import TransferConfig

    path = Path(path)
    chunk = part_size(path.stat().st_size)
    transfer = TransferConfig(
        multipart_threshold=chunk, multipart_chunksize=chunk, max_concurrency=8,
        use_threads=True,
    )
    _client(grant).upload_file(
        str(path), grant.bucket, grant.key, Config=transfer, Callback=progress,
    )
