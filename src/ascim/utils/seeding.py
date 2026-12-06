"""Deterministic seeding (docs/spec.md §5 rule 6)."""

from __future__ import annotations

import os
import random
import warnings

import numpy as np
import torch

CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def set_seed(seed: int) -> torch.Generator:
    """Seed python, numpy and torch, and switch torch to deterministic mode.

    Sets ``CUBLAS_WORKSPACE_CONFIG`` as a fallback (needed for deterministic
    cuBLAS; it only takes effect if set before the first CUDA call, so the
    conda env should set it, see README). Warns if CUDA is already initialized
    and the variable did not have the right value. Also sets the cuDNN
    deterministic flags and
    ``torch.use_deterministic_algorithms(True, warn_only=True)``.

    Returns a ``torch.Generator`` seeded with ``seed``; pass it to DataLoaders
    (``generator=``) together with ``worker_init_fn=seed_worker``.
    """
    if (
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG
        and torch.cuda.is_initialized()
    ):
        warnings.warn(
            "CUDA was initialized before CUBLAS_WORKSPACE_CONFIG="
            f"{CUBLAS_WORKSPACE_CONFIG} was set; cuBLAS may be non-deterministic "
            "in this process. Set it on the conda env (see README) or call "
            "set_seed before any CUDA use.",
            RuntimeWarning,
            stacklevel=2,
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` for DataLoader workers: seed python and numpy.

    Each worker's torch seed is already derived from the DataLoader generator;
    this propagates it to ``random`` and ``numpy``.
    """
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
