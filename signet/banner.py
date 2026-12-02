"""The startup banner.

Colour is 256-colour ANSI, off unless the stream is a terminal and off entirely
under NO_COLOR. That is not politeness: several commands are consumed by the
shell, and `signet owner settings > current.json` would write escape codes into
a document that is meant to be posted back.
"""

from __future__ import annotations

import os
import sys

LOGO = r"""
  _____ _____ _____ _   _ ______ _______
 / ____|_   _/ ____| \ | |  ____|__   __|
| (___   | || |  __|  \| | |__     | |
 \___ \  | || | |_ | . ` |  __|    | |
 ____) |_| || |__| | |\  | |____   | |
|_____/|_____\_____|_| \_|______|  |_|
"""

TAGLINE = """        SIGN LANGUAGE INTELLIGENCE NETWORK

        Miners build. Validators verify.
        Better models earn the network."""

#: Cyan to purple down the six rows, which is the mark's own gradient.
_LOGO_RAMP = (51, 45, 39, 105, 99, 93)
_DIM, _READY = 240, 78


def colour_enabled(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    if os.environ.get("TERM", "") in ("dumb", ""):
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def _paint(text: str, code: int, on: bool) -> str:
    return f"\033[38;5;{code}m{text}\033[0m" if on else text


def render(colour: bool = False) -> str:
    rows = LOGO.strip("\n").split("\n")
    logo = "\n".join(
        _paint(row, _LOGO_RAMP[min(index, len(_LOGO_RAMP) - 1)], colour)
        for index, row in enumerate(rows)
    )
    return (
        f"\n{logo}\n\n{_paint(TAGLINE, _DIM, colour)}\n\n"
        f"{_paint('[+] initializing signet...', _READY, colour)}\n"
    )


def show(stream=None) -> None:
    """Print the banner, to stderr by default so it never reaches a pipe."""
    stream = stream or sys.stderr
    print(render(colour=colour_enabled(stream)), file=stream)
