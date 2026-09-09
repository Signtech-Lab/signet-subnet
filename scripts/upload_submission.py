"""Publish a submission to the Signet store and print its manifest.

A miner runs this once per submission. It uploads every file the model needs
under ``<prefix>/<revision>/`` in the subnet's bucket, then prints the manifest
to commit: with each file's SHA-256 already filled in, since those hashes are
what the chain pins and what the validator verifies before it runs anything.

Credentials come from the environment and are never written anywhere:

    eval "$(python scripts/fetch_upload_grant.py --hotkey <ss58> --export)"

which sets SIGNET_R2_ENDPOINT, SIGNET_R2_ACCESS_KEY_ID,
SIGNET_R2_SECRET_ACCESS_KEY and SIGNET_R2_SESSION_TOKEN from a grant sealed to
your hotkey. Nobody issues you a key by hand: you commit a request on chain and
collect the grant. See signet/grants/.

    python scripts/upload_submission.py --model-dir ./my-model \\
        --prefix 5FyourHotkey/asl --revision v1 \\
        --total-parameters 610000000 --architecture-family pose-encoder+mt5 \\
        --base-model google/mt5-base

A revision is written once. Re-publishing under a revision already committed
changes bytes the chain has pinned, and every validator will reject the
submission on the hash gate rather than score it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signet.common import constants as C  # noqa: E402
from signet.miner.submit import SubmissionPlan, build_manifest, preflight  # noqa: E402


def client():
    try:
        import boto3
    except ImportError:  # pragma: no cover - miner-side convenience
        raise SystemExit("boto3 is needed to upload: pip install 'signet-subnet[r2]'") from None

    missing = [k for k in ("SIGNET_R2_ACCESS_KEY_ID", "SIGNET_R2_SECRET_ACCESS_KEY",
                           "SIGNET_R2_ENDPOINT") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"set {', '.join(missing)} first; see this file's docstring")

    # A grant from scripts/fetch_upload_grant.py is a temporary credential, so
    # it carries a session token; a long-lived key does not. Passing None for a
    # key that has no token is what boto3 expects, so the same call serves both.
    return boto3.client(
        "s3",
        endpoint_url=os.environ["SIGNET_R2_ENDPOINT"],
        aws_access_key_id=os.environ["SIGNET_R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["SIGNET_R2_SECRET_ACCESS_KEY"],
        aws_session_token=os.environ.get("SIGNET_R2_SESSION_TOKEN") or None,
        region_name="auto",
    )


def upload_failure(exc: Exception, key: str) -> str:
    """Say what the store's refusal probably means, without guessing over it.

    The store answers an incomplete credential with `InvalidAccessKeyId` or
    `SignatureDoesNotMatch`, neither of which says which piece is wrong. The most
    common cause by far is a grant used without its session token: a grant is a
    temporary credential, so leaving the token out is not a smaller credential
    but an invalid one, and the three variables that are set look complete.

    The original error is still reported. This adds the reading, and only when
    the evidence for it is actually present.
    """
    message = f"upload of {key} failed: {type(exc).__name__}: {exc}"
    code = ""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code", ""))
    if code in {"InvalidAccessKeyId", "SignatureDoesNotMatch", "AccessDenied", "403"} \
            and not os.environ.get("SIGNET_R2_SESSION_TOKEN"):
        message += (
            "\n\nSIGNET_R2_SESSION_TOKEN is not set. A grant is a temporary "
            "credential and is invalid without it. Collect the grant with "
            "`eval \"$(signet miner fetch --hotkey <your-ss58> --export)\"`, which "
            "sets all four variables, rather than exporting them by hand."
        )
    elif code == "AccessDenied":
        message += (
            "\n\nA grant may only write its own prefix. Check that --prefix starts "
            "with the hotkey the grant was issued to, and that it has not expired."
        )
    return message


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--prefix", required=True, help="your key prefix, e.g. <hotkey>/asl")
    ap.add_argument("--revision", required=True, help="one immutable submission, e.g. v1")
    ap.add_argument("--hotkey", required=True,
                    help="the hotkey that will commit this; the validator drops a "
                         "submission whose manifest names a different one")
    ap.add_argument("--entry", default=C.MODEL_ENTRY_DEFAULT)
    ap.add_argument("--runtime", default=C.DEFAULT_RUNTIME)
    ap.add_argument("--total-parameters", type=int, required=True)
    ap.add_argument("--trainable-parameters", type=int, default=0)
    ap.add_argument("--architecture-family", required=True)
    ap.add_argument("--base-model", required=True, help="what the model started from")
    ap.add_argument("--precision", default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bucket", default=C.SUBMISSION_BUCKET)
    ap.add_argument("--dry-run", action="store_true", help="hash and print, upload nothing")
    args = ap.parse_args()

    files = sorted(
        str(p.relative_to(args.model_dir))
        for p in args.model_dir.rglob("*") if p.is_file()
    )
    if not files:
        raise SystemExit(f"no files under {args.model_dir}")

    # Built through the same library call the tests exercise. An inline copy
    # here is how the two drift: this script was correct while `build_manifest`
    # defaulted to a provider the schema rejects, and nothing caught it because
    # nothing called it.
    manifest = build_manifest(
        SubmissionPlan(
            hotkey=args.hotkey,
            repo=args.prefix,
            revision=args.revision,
            model_dir=args.model_dir,
            files=files,
            total_parameters=args.total_parameters,
            trainable_parameters=args.trainable_parameters,
            architecture_family=args.architecture_family,
            base_model_provenance=args.base_model,
            entry=args.entry,
            runtime=args.runtime,
            precision=args.precision,
            declared_seed=args.seed,
        )
    )

    # Every check a validator runs at admission, before a byte is uploaded.
    if problems := preflight(manifest):
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        raise SystemExit("manifest would be rejected; nothing uploaded")

    if not args.dry_run:
        s3 = client()
        for name in files:
            key = f"{args.prefix}/{args.revision}/{name}"
            try:
                s3.upload_file(str(args.model_dir / name), args.bucket, key)
            except Exception as exc:
                raise SystemExit(upload_failure(exc, key)) from exc
            print(f"  uploaded {key}", flush=True)

    print(f"\nreadable at {manifest.model.base_url}/")
    print(json.dumps(manifest.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
