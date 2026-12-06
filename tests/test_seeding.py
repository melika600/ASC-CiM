"""Tests for ascim.utils.seeding."""

from __future__ import annotations

import os
import random
import warnings

import numpy as np
import pytest
import torch

from ascim.utils.seeding import CUBLAS_WORKSPACE_CONFIG, seed_worker, set_seed


def _draws(seed: int) -> tuple[float, float, torch.Tensor, torch.Tensor]:
    generator = set_seed(seed)
    return (
        random.random(),
        float(np.random.rand()),
        torch.rand(4),
        torch.rand(4, generator=generator),
    )


def test_same_seed_same_draws() -> None:
    a, b = _draws(3), _draws(3)
    assert a[0] == b[0] and a[1] == b[1]
    assert torch.equal(a[2], b[2]) and torch.equal(a[3], b[3])


def test_different_seed_different_draws() -> None:
    a, b = _draws(3), _draws(4)
    assert a[0] != b[0] and not torch.equal(a[2], b[2])


def test_set_seed_flags() -> None:
    generator = set_seed(0)
    assert isinstance(generator, torch.Generator)
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == CUBLAS_WORKSPACE_CONFIG
    assert torch.backends.cudnn.deterministic
    assert not torch.backends.cudnn.benchmark
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()


def test_warns_if_cuda_initialized_without_cublas_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.warns(RuntimeWarning, match="CUBLAS_WORKSPACE_CONFIG"):
        set_seed(0)
    with warnings.catch_warnings():  # variable now set: no warning
        warnings.simplefilter("error")
        set_seed(0)


def _train_step(seed: int) -> list[torch.Tensor]:
    generator = set_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(10, 16), torch.nn.ReLU(), torch.nn.Linear(16, 3)
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for _ in range(2):
        x = torch.randn(8, 10, generator=generator)
        y = torch.randint(0, 3, (8,), generator=generator)
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    return [p.detach().clone() for p in model.parameters()]


def test_identical_training_steps_give_identical_weights() -> None:
    first, second = _train_step(0), _train_step(0)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_seed_worker_is_reproducible() -> None:
    def draws() -> tuple[float, float]:
        torch.manual_seed(123)
        seed_worker(0)
        return random.random(), float(np.random.rand())

    assert draws() == draws()
