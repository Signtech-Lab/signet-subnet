"""Check that every pinned runtime is pullable by a validator with no credentials.

`tests/unit/test_runtime_profiles.py` proves a digest is well-formed and not a
placeholder. That is a structural check and it runs offline. It cannot tell you
the one thing that actually matters on the day: whether the image is *there*,
and whether an anonymous puller can reach it.

Those are different failures with the same symptom. A digest can be perfectly
formed, and correct, and still unreachable because the package was left private
— which is exactly the state this repository was in when the check was written.
Nothing in the subnet notices: a pull failure raises into the round's
infrastructure path, so validators abstain, politely, forever, and the constant
that caused it reads as completely normal.

So this asks the registry directly, with no token, the way a validator would.

Run it by hand or let CI do it:

    python3 scripts/check_runtime_digests.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signet.common import constants as C  # noqa: E402

#: Registries that hand out anonymous pull tokens, and where to ask for one.
_TOKEN_ENDPOINTS = {
    "ghcr.io": "https://ghcr.io/token?scope=repository:{repo}:pull&service=ghcr.io",
}

_MANIFEST_TYPES = ", ".join(
    (
        "application/vnd.docker.distribution.manifest.v2+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.oci.image.index.v1+json",
    )
)


def _anonymous_token(registry: str, repo: str) -> str | None:
    endpoint = _TOKEN_ENDPOINTS.get(registry)
    if endpoint is None:
        return None
    try:
        with urllib.request.urlopen(endpoint.format(repo=repo), timeout=30) as response:
            return json.load(response).get("token")
    except (urllib.error.URLError, json.JSONDecodeError):
        return None


def check(profile: str, reference: str) -> str | None:
    """Return a human-readable problem, or None when the image is reachable."""
    if "@" not in reference:
        return f"{reference!r} is not pinned by digest"
    name, digest = reference.split("@", 1)
    registry, _, repo = name.partition("/")

    url = f"https://{registry}/v2/{repo}/manifests/{digest}"
    request = urllib.request.Request(url, method="HEAD")
    request.add_header("Accept", _MANIFEST_TYPES)
    token = _anonymous_token(registry, repo)
    if token:
        request.add_header("Authorization", f"Bearer {token}")

    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status == 200:
                return None
            return f"registry answered HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return (
                f"HTTP {exc.code}: not readable without credentials. The package is "
                "private; every validator will fail to pull it and abstain."
            )
        if exc.code == 404:
            return f"HTTP 404: no image published at {digest[:19]}..."
        return f"HTTP {exc.code}"
    except urllib.error.URLError as exc:
        return f"could not reach {registry}: {exc.reason}"


def main() -> int:
    problems: list[str] = []
    for profile, reference in sorted(C.RUNTIME_PROFILES.items()):
        problem = check(profile, reference)
        if problem is None:
            print(f"  ok       {profile}: {reference}")
        else:
            print(f"  BROKEN   {profile}: {problem}")
            problems.append(profile)

    if problems:
        print(
            f"\n{len(problems)} runtime profile(s) unreachable: {', '.join(problems)}.\n"
            "A validator cannot pull these, so every submission naming one costs a\n"
            "round to nobody's benefit. Publish the image, or make the package public.",
            file=sys.stderr,
        )
        return 1
    print(f"\nall {len(C.RUNTIME_PROFILES)} runtime profile(s) pullable anonymously")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
