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
from pathlib import Path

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


def download(url: str, dest: Path, *, max_bytes: int, timeout: float = 300.0,
             schemes: tuple[str, ...] = ("https",)) -> int:
    """Stream the URL's body into ``dest``; return the byte count.

    Refuses a body longer than ``max_bytes`` without reading past it, and writes
    to ``dest`` only once the whole body has arrived: a broken download leaves
    nothing behind that could be mistaken for the file. Only ``schemes`` are
    fetched, before and after redirects: the URLs come from the API's answers,
    and a ``file:`` or plain ``http:`` one is never what it should send.
    """
    from urllib.parse import urlsplit

    if urlsplit(url).scheme not in schemes:
        raise FetchError(f"refusing to fetch {_redacted(url)}: only {', '.join(schemes)} URLs")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    written = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, \
                open(partial, "wb") as out:
            if urlsplit(response.geturl()).scheme not in schemes:
                raise FetchError(f"{_redacted(url)} redirected to a non-{'/'.join(schemes)} URL")
            while chunk := response.read(1 << 20):
                written += len(chunk)
                if written > max_bytes:
                    raise FetchError(f"{_redacted(url)} is larger than the {max_bytes} bytes expected")
                out.write(chunk)
    except urllib.error.HTTPError as exc:
        partial.unlink(missing_ok=True)
        raise FetchError(f"HTTP {exc.code} for {_redacted(url)}") from exc
    except urllib.error.URLError as exc:
        partial.unlink(missing_ok=True)
        raise FetchError(f"{_redacted(url)} unreachable: {exc.reason}") from exc
    except (OSError, FetchError):
        partial.unlink(missing_ok=True)
        raise
    partial.replace(dest)
    return written


def _redacted(url: str) -> str:
    """A URL without its query string: a presigned link's signature stays out of logs."""
    return url.split("?", 1)[0]
