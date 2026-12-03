"""One command for everything a miner, a validator or the owner runs.

Before this there were two entry points and eleven scripts, and knowing which to
run meant reading the directory. The work is the same; this is the front door.

    signet miner check     check a weights file the way the API will
    signet miner submit    pay the fee, upload, and get a signed receipt
    signet miner status    show your submission for a round
    signet miner eval      score yourself on clips you control

    signet validator run        score rounds and set weights
    signet validator provision  install the runtime submissions execute in
    signet validator rehearse   run a full round without touching the chain
    signet validator corpus     build the held-out index
    signet validator sync       fetch each round's models and evaluation data

    signet audit verify    check a published round follows from its evidence

    signet owner settings   show or change the API's submission settings
    signet owner spec       derive an architecture spec from a checkpoint
    signet owner pool       build a public-corpus pool for a rehearsal

Each command is the script it always was, so `--help` on any of them is that
script's own help and there is one implementation rather than two that drift.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from signet import banner

ROOT = Path(__file__).resolve().parents[1]

#: Commands that keep running, and so have something to start up.
LONG_RUNNING = {("validator", "run")}


def _banner_suppressed() -> bool:
    return bool(os.environ.get("SIGNET_NO_BANNER"))


@dataclass(frozen=True)
class Command:
    """One subcommand, and the file that already does the work."""

    name: str
    path: str
    summary: str


GROUPS: dict[str, tuple[str, tuple[Command, ...]]] = {
    "miner": (
        "submit a model for the current round",
        (
            Command("check", "scripts/check_submission.py",
                    "check a weights file the way the API will"),
            Command("submit", "scripts/submit_model.py",
                    "pay the fee, upload, and get a signed receipt"),
            Command("status", "scripts/submission_status.py",
                    "show your submission for a round"),
            Command("eval", "scripts/local_eval.py",
                    "score yourself on clips you control"),
        ),
    ),
    "validator": (
        "score rounds on private data",
        (
            Command("run", "neurons/validator.py",
                    "score rounds and set weights"),
            Command("provision", "scripts/provision_runtime.py",
                    "install and verify the runtime submissions execute in"),
            Command("rehearse", "scripts/rehearse_round.py",
                    "run a full round without touching the chain"),
            Command("corpus", "scripts/build_corpus_index.py",
                    "build the held-out index from clips and translations"),
            Command("sync", "scripts/sync_round_data.py",
                    "fetch each round's models and evaluation data, verified"),
        ),
    ),
    "audit": (
        "check a published round",
        (
            Command("verify", "scripts/verify_audit_bundle.py",
                    "check a round bundle follows from its own evidence"),
        ),
    ),
    "owner": (
        "run the subnet's own services",
        (
            Command("settings", "scripts/owner_settings.py",
                    "show or change the API's submission settings"),
            Command("spec", "scripts/architecture_spec.py",
                    "derive an architecture spec from a checkpoint"),
            Command("pool", "scripts/pool_from_public_corpora.py",
                    "assemble a public-corpus pool for a rehearsal"),
        ),
    ),
}


def _usage() -> str:
    lines = ["signet <group> <command> [options]", ""]
    for group, (summary, commands) in GROUPS.items():
        lines.append(f"  {group:<10} {summary}")
        for command in commands:
            lines.append(f"    {command.name:<12} {command.summary}")
        lines.append("")
    lines.append("Any command's own options: signet <group> <command> --help")
    return "\n".join(lines)


def _run(command: Command, argv: list[str], invoked_as: str) -> int:
    """Hand off to the script, with argv shaped as if it had been called directly."""
    target = ROOT / command.path
    if not target.is_file():
        print(f"signet: {command.path} is missing from this checkout", file=sys.stderr)
        return 2
    # The file is compiled and executed rather than imported: these are scripts
    # with a __main__ guard, and running them keeps one implementation instead
    # of a wrapper that drifts from it.
    #
    # Not runpy.run_path, which replaces sys.argv[0] with the file path, so
    # every --help would read "usage: provision_runtime.py" rather than the
    # command the user typed.
    sys.argv = [invoked_as, *argv]
    namespace = {"__name__": "__main__", "__file__": str(target), "__doc__": None}
    try:
        exec(compile(target.read_text(encoding="utf-8"), str(target), "exec"), namespace)
    except SystemExit as raised:
        # SystemExit.code is whatever was raised. `raise SystemExit("message")`
        # is how every script here reports a fatal error, and int() on that
        # message raises ValueError: the message the user needed was replaced by
        # a traceback, and the process still exited 0. So the three cases are
        # separated: an int is a status, None is success, and anything else is a
        # message to print, exiting non-zero as the script intended.
        code = raised.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        print(f"{invoked_as}: {code}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    # Handled before argparse sees it. With add_help=False an explicit --help is
    # just an unrecognised option, so it lands in the leftovers and the group
    # reads as unset: asking for help would then exit non-zero, which is what a
    # shell treats as the command having failed.
    if not argv:
        banner.show(stream=sys.stderr)
        print(_usage(), file=sys.stderr)
        return 1
    if argv[0] in ("-h", "--help", "help"):
        banner.show(stream=sys.stdout)
        print(_usage())
        return 0

    parser = argparse.ArgumentParser(
        prog="signet", add_help=False,
        description="The Signet subnet: one command for miners, validators and the owner.",
    )
    parser.add_argument("group", nargs="?")
    parser.add_argument("command", nargs="?")
    known, rest = parser.parse_known_args(argv)


    if known.group not in GROUPS:
        print(f"signet: no such group {known.group!r}\n", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        return 2

    summary, commands = GROUPS[known.group]
    if known.command in (None, "-h", "--help"):
        # A named group with no command is a usage error; asking that group for
        # help is not.
        stream = sys.stdout if known.command else sys.stderr
        print(f"signet {known.group}: {summary}\n", file=stream)
        for command in commands:
            print(f"  {command.name:<12} {command.summary}", file=stream)
        return 0 if known.command else 1

    for command in commands:
        if command.name == known.command:
            # A startup screen belongs on the things that stay running. The rest
            # are one-shot commands whose output is often piped or eval'd, and a
            # banner in front of those is noise at best and executed at worst.
            if (known.group, known.command) in LONG_RUNNING and not _banner_suppressed():
                banner.show(stream=sys.stderr)
            return _run(command, rest, f"signet {known.group} {known.command}")

    print(f"signet {known.group}: no such command {known.command!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
