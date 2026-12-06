"""Dummy run: exercises seeding and provenance end to end.

Usage:
    python scripts/dummy_run.py [--runs-root DIR] [--seed N]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ascim.utils.logging import get_logger
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, create_run_dir, write_metrics
from ascim.utils.seeding import set_seed


def main() -> Path:
    """Create one complete run directory and return its path."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    generator = set_seed(args.seed)
    config = {"name": "dummy", "seed": args.seed, "n_samples": 8}
    run_dir = create_run_dir("dummy", config, args.seed, runs_root=args.runs_root)
    logger = get_logger(run_dir)
    value = torch.rand(config["n_samples"], generator=generator).mean().item()
    write_metrics(run_dir, {"dummy_metric": value})
    logger.info("dummy_metric=%.6f written to %s", value, run_dir)
    return run_dir


if __name__ == "__main__":
    main()
