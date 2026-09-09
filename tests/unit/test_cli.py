"""The CLI is a front door, so what it must not do is lie about what is behind it.

Every command names a file that has to exist, and the dispatch has to reach that
file rather than a stale copy of its arguments. Both are things a rename breaks
silently: the command keeps working in the shell until someone runs the one
subcommand nobody tried.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from signet import cli

ROOT = Path(__file__).resolve().parents[2]


def test_every_command_points_at_a_file_that_exists():
    """The failure this prevents: a script is renamed, the CLI still lists it,
    and the miner who needs it finds out at the moment they need it."""
    missing = [
        f"{group} {command.name} -> {command.path}"
        for group, (_summary, commands) in cli.GROUPS.items()
        for command in commands
        if not (cli.ROOT / command.path).is_file()
    ]
    assert not missing, missing


def test_every_command_has_a_summary_and_a_unique_name():
    for group, (summary, commands) in cli.GROUPS.items():
        assert summary and not summary.endswith("."), group
        names = [command.name for command in commands]
        assert len(names) == len(set(names)), f"{group} repeats a command name"
        for command in commands:
            assert command.summary and not command.summary.endswith("."), command.name


def test_the_usage_line_names_the_command_not_the_file(capsys):
    """`signet miner fetch --help` should say so, not name the script that
    happens to implement it. runpy would have got this wrong."""
    assert cli.main(["miner", "fetch", "--help"]) == 0
    assert "usage: signet miner fetch" in capsys.readouterr().out


def test_arguments_reach_the_script(capsys):
    """A dropped argument would surface as a default silently taking effect."""
    assert cli.main(["validator", "provision", "--profile", "no-such-profile", "--check"]) == 1
    assert "no-such-profile" in capsys.readouterr().out


def test_an_unknown_group_or_command_is_refused(capsys):
    assert cli.main(["nosuch"]) == 2
    assert cli.main(["miner", "nosuch"]) == 2
    assert "no such" in capsys.readouterr().err


def test_help_lists_every_group_and_command(capsys):
    assert cli.main(["--help"]) == 0
    printed = capsys.readouterr().out
    for group, (_summary, commands) in cli.GROUPS.items():
        assert group in printed
        for command in commands:
            assert command.name in printed


def test_a_bare_group_lists_its_commands(capsys):
    assert cli.main(["miner"]) == 1  # nothing ran, so not a success
    printed = capsys.readouterr().err
    assert "upload" in printed and "grant" in printed


# ---------------------------------------------------------------------------
# The banner
#
# It is decoration wrapped around claims, so the tests are about the claims: no
# escape codes down a pipe, no line asserting something that was not checked.
# ---------------------------------------------------------------------------

class TestBanner:
    def test_no_escape_codes_reach_a_pipe(self, capsys):
        """`eval "$(signet miner fetch --export)"` is a real invocation. A logo
        on stdout would be executed by the shell rather than read."""
        cli.main(["--help"])
        assert "\033" not in capsys.readouterr().out

    def test_colour_is_off_unless_the_stream_is_a_terminal(self, monkeypatch):
        from signet import banner

        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.delenv("FORCE_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")

        class Terminal:
            def isatty(self): return True

        assert banner.colour_enabled(Terminal()) is True
        assert banner.colour_enabled(object()) is False
        monkeypatch.setenv("NO_COLOR", "1")
        assert banner.colour_enabled(Terminal()) is False

    def test_the_banner_is_pure_ascii(self):
        """The repository is ASCII throughout; the box-drawing variant of this
        logo would have reintroduced the characters we removed."""
        from signet import banner

        assert banner.LOGO.isascii() and banner.TAGLINE.isascii()


def test_every_flag_the_docs_pass_to_a_command_exists_on_it():
    """A documented flag that argparse rejects is worse than an undocumented one.

    The reader copies the line, gets `unrecognized arguments`, and has no way to
    tell whether the flag was renamed or they mistyped it. `--help` is the only
    authority, so it is asked, rather than a list here being kept in step by hand.

    Slow by the standards of this file (one subprocess per command) and worth it:
    these lines are the first thing a new miner or validator runs.
    """
    docs = [
        path for path in ROOT.rglob("*.md")
        if path.name != "CHANGELOG.md"
        and not any(part in {".venv", "node_modules", "state", ".git"} for part in path.parts)
    ]
    documented: dict[tuple[str, str], set[str]] = {}
    for path in docs:
        for match in re.finditer(
            r"signet\s+(miner|validator|audit|owner)\s+([a-z]+)([^\n`]*)",
            path.read_text(encoding="utf-8"),
        ):
            group, command, rest = match.groups()
            for flag in re.findall(r"(--[a-z][\w.-]*)", rest):
                documented.setdefault((group, command), set()).add(flag)

    assert documented, "no documented invocations found; the check would be vacuous"

    missing = []
    for (group, command), flags in sorted(documented.items()):
        helptext = subprocess.run(
            [sys.executable, "-m", "signet.cli", group, command, "--help"],
            capture_output=True, text=True, cwd=ROOT,
        ).stdout
        missing += [f"signet {group} {command} {flag}" for flag in sorted(flags)
                   if flag not in helptext]
    assert not missing, f"the docs pass flags these commands do not accept: {missing}"
