"""Operator configuration.

Everything here is tunable without forking consensus. If a setting changes what
a submission *means* or how it is *scored*, it belongs in ``constants`` instead —
two validators disagreeing on anything in this module must still produce
identical scores.

Sources, lowest precedence first: defaults, environment, command line.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(f"SIGNET_{name}", default)


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        # A mistyped netuid must not quietly become the default.
        raise ValueError(f"SIGNET_{name} must be an integer, got {raw!r}") from exc


@dataclass
class Config:
    """Runtime configuration for either neuron role."""

    netuid: int = 0
    network: str = "finney"
    wallet_name: str = "default"
    wallet_hotkey: str = "default"

    workdir: Path = Path("./state")
    corpus_index: Path = Path("./state/corpus/index.json")
    corpus_history: Path = Path("./state/corpus/history.json")
    clips_root: Path = Path("./state/corpus/clips")
    records_dir: Path = Path("./state/records")

    log_level: str = "INFO"
    #: Skip BLEURT. It is the heaviest metric and the highest-weighted, so this
    #: is for local iteration only — a validator running with it off is not
    #: computing the network's score.
    skip_bleurt: bool = False
    #: Allow a missing draw-history file. Only a validator's first round has
    #: none; afterwards a missing file means the cooldown would be void.
    bootstrap_history: bool = False

    def ensure_dirs(self) -> None:
        for path in (self.workdir, self.records_dir):
            Path(path).mkdir(parents=True, exist_ok=True)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--netuid", type=int, default=_env_int("NETUID", 0))
    parser.add_argument("--network", default=_env("NETWORK", "finney"))
    parser.add_argument("--wallet.name", dest="wallet_name", default=_env("WALLET_NAME", "default"))
    parser.add_argument("--wallet.hotkey", dest="wallet_hotkey", default=_env("WALLET_HOTKEY", "default"))
    parser.add_argument("--workdir", type=Path, default=Path(_env("WORKDIR", "./state")))
    parser.add_argument("--corpus-index", type=Path, default=Path(_env("CORPUS_INDEX", "./state/corpus/index.json")))
    parser.add_argument("--corpus-history", type=Path, default=Path(_env("CORPUS_HISTORY", "./state/corpus/history.json")))
    parser.add_argument("--clips-root", type=Path, default=Path(_env("CLIPS_ROOT", "./state/corpus/clips")))
    parser.add_argument("--records-dir", type=Path, default=Path(_env("RECORDS_DIR", "./state/records")))
    parser.add_argument("--log-level", default=_env("LOG_LEVEL", "INFO"))
    parser.add_argument("--skip-bleurt", action="store_true")
    parser.add_argument("--bootstrap-history", action="store_true",
                        help="accept a missing corpus history file (first round only)")


def build_config(args: argparse.Namespace) -> Config:
    config = Config(
        netuid=args.netuid,
        network=args.network,
        wallet_name=args.wallet_name,
        wallet_hotkey=args.wallet_hotkey,
        workdir=args.workdir,
        corpus_index=args.corpus_index,
        corpus_history=args.corpus_history,
        clips_root=args.clips_root,
        records_dir=args.records_dir,
        log_level=args.log_level,
        skip_bleurt=getattr(args, "skip_bleurt", False),
        bootstrap_history=getattr(args, "bootstrap_history", False),
    )
    config.ensure_dirs()
    return config

