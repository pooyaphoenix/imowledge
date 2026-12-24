"""Logging setup used by the CLI and the web service."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

log = logging.getLogger("imowledge")


def setup_logging(data_dir: str | Path, console=None, verbose: bool = False) -> Path:
    """Write a detailed log file and, if a Rich console is given, show it live."""
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "imowledge.log"
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    log.setLevel(logging.DEBUG)
    file = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
    log.addHandler(file)
    if console is not None:
        from rich.logging import RichHandler

        screen = RichHandler(console=console, show_path=False, markup=False)
        screen.setLevel(logging.DEBUG if verbose else logging.INFO)
        log.addHandler(screen)
    return path
