"""Give the sandbox a size-capped writable scratch, then hand off to it.

Bubblewrap can mount a tmpfs but not size one — 0.6.1 has no ``--size`` — and an
unbounded tmpfs is a denial of service rather than a convenience: it is RAM, and
a submission that fills it takes the host down along with every other submission
in the round. A tmpfs *can* be sized by an unprivileged process that owns its own
user and mount namespace, which is what this program is for: it mounts the
scratch, then execs the sandbox, which inherits the mount and the cap with it.

Invoked by ``validator.executor``, never by hand::

    unshare --user --map-root-user --mount \\
        python -m signet.validator.scratchfs <dir> <bytes> -- <argv...>

It is deliberately the smallest program in the package. It runs *before* the
sandbox exists, with a mount namespace and a mapped root, so a bug here is a bug
outside every isolation boundary the validator relies on. It parses three
arguments, makes one syscall, and execs; it never touches the submission, the
model directory or the output.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys

USAGE = "usage: python -m signet.validator.scratchfs <dir> <size-bytes> -- <argv...>"


def mount_tmpfs(target: str, size_bytes: int) -> None:
    """Mount a tmpfs of exactly ``size_bytes`` on ``target``.

    Raises ``OSError`` rather than continuing on failure. An unsized scratch is
    the condition this exists to prevent, so falling through to one would defeat
    the point — and it would do it invisibly, which is worse than not starting.
    """
    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    libc.mount.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_char_p,
    ]
    # mode=1777 because the sandbox writes here as an ordinary user and /tmp is
    # expected to be world-writable with the sticky bit; nothing else shares it.
    options = f"size={int(size_bytes)},mode=1777".encode()
    if libc.mount(b"tmpfs", target.encode(), b"tmpfs", 0, options) != 0:
        err = ctypes.get_errno()
        raise OSError(
            err,
            f"could not mount a {size_bytes}-byte tmpfs on {target}: {os.strerror(err)}. "
            "This needs an unprivileged user namespace with a mount namespace "
            "(unshare --user --map-root-user --mount); see docs/validator.md.",
        )


def main(argv: list[str]) -> int:
    if "--" not in argv or argv.index("--") != 2:
        print(USAGE, file=sys.stderr)
        return 2
    target, size, command = argv[0], argv[1], argv[3:]
    if not command:
        print(USAGE, file=sys.stderr)
        return 2
    try:
        size_bytes = int(size)
    except ValueError:
        print(f"{USAGE}\nsize must be an integer number of bytes, got {size!r}", file=sys.stderr)
        return 2

    mount_tmpfs(target, size_bytes)
    os.execvp(command[0], command)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
