"""Run logging: console plus ``run.log`` inside the run directory."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

LOG_FILENAME = "run.log"
_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def get_logger(run_dir: Path | str, name: str = "ascim") -> logging.Logger:
    """Return a logger writing to stdout and ``<run_dir>/run.log``.

    Handlers from an earlier call are replaced, so one process can log
    several runs in sequence.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter(_FORMAT)
    for handler in (
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(Path(run_dir) / LOG_FILENAME),
    ):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
