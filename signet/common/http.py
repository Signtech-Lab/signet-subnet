"""Outbound HTTP, with the one header that has to be on every request.

The submission store sits behind Cloudflare, which answers the default
``Python-urllib/3.x`` user agent with **403 on objects that are publicly
readable**. Measured: the same URL that returns 200 to curl and 200 to httpx
returns 403 to `urllib.request.urlopen` with no headers set, and 200 as soon as
any explicit ``User-Agent`` is present.

That is a bad failure to leave lying around. It looks exactly like a permissions
problem, so the reader goes looking at bucket policy and credentials for
something that is neither, and it only appears against the real store: a test
double, a local file and a plain S3 endpoint all answer fine.

So there is one function. Anything in this package that fetches over HTTP goes
through it rather than remembering a header.
"""

from __future__ import annotations

import urllib.error
import urllib.request

from signet import __spec_version__

#: Sent on every outbound request. The spec version is in it deliberately: an
#: operator reading store logs can tell which protocol version asked.
USER_AGENT = f"signet/{__spec_version__}"


class FetchError(RuntimeError):
    """A request did not return a body."""


def fetch_bytes(url: str, *, timeout: float = 60.0) -> bytes:
    """GET the URL and return its body, or raise :class:`FetchError`."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise FetchError(f"HTTP {exc.code} for {url}") from exc
    except urllib.error.URLError as exc:
        raise FetchError(f"{url} unreachable: {exc.reason}") from exc
