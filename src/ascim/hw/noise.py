"""Cell noise models.

A noise model is a module ``noise(cells, full_scale, role)`` that returns the
noisy cell values. New models (for example conductance-dependent noise)
subclass :class:`CellNoise`; the crossbar layers do not change.

Training mode: a new sample on every call. Eval mode: a fixed "chip instance"
selected with :meth:`CellNoise.set_chip`. The instance is a standard-normal
pattern that depends only on (chip seed, layer index, role, shape), not on σ,
b_w or the scheme. All sweep points therefore see the same patterns (common
random numbers), and Scheme A's W+ cells and Scheme B's W' cells of a layer
get the same pattern.
"""

from __future__ import annotations

import hashlib

import torch
from torch import nn


class CellNoise(nn.Module):
    """Base class: fixed standard-normal patterns per chip instance."""

    def __init__(self, layer_index: int) -> None:
        super().__init__()
        self.layer_index = layer_index
        self.chip_seed: int | None = None
        self._patterns: dict[tuple[str, tuple[int, ...]], torch.Tensor] = {}

    def set_chip(self, seed: int | None) -> None:
        """Select the evaluation noise instance (``None`` = none selected)."""
        self.chip_seed = seed
        self._patterns = {}

    def standard_normal(self, like: torch.Tensor, role: str) -> torch.Tensor:
        """N(0, 1) values shaped like ``like``: fresh in training, fixed per chip in eval."""
        if self.training:
            return torch.randn_like(like)
        if self.chip_seed is None:
            raise RuntimeError("cell noise in eval mode needs a chip instance: call "
                               "set_chip(seed) on the model first")
        key = (role, tuple(like.shape))
        if key not in self._patterns:
            tag = f"{self.chip_seed}/{self.layer_index}/{role}".encode()
            seed = int.from_bytes(hashlib.sha256(tag).digest()[:8], "little") >> 1
            generator = torch.Generator().manual_seed(seed)
            pattern = torch.randn(like.shape, generator=generator, dtype=torch.float64)
            self._patterns[key] = pattern.to(device=like.device, dtype=like.dtype)
        return self._patterns[key]

    def forward(self, cells: torch.Tensor, full_scale: torch.Tensor | float,
                role: str) -> torch.Tensor:
        """Return the noisy cell values (before the clamp at 0)."""
        raise NotImplementedError


class AdditiveGaussianNoise(CellNoise):
    """n ~ N(0, (σ·w_max_cell)²) added to every stored cell value."""

    def __init__(self, sigma: float, layer_index: int) -> None:
        super().__init__(layer_index)
        if sigma <= 0:
            raise ValueError(f"sigma must be > 0, got {sigma}")
        self.sigma = sigma

    def forward(self, cells: torch.Tensor, full_scale: torch.Tensor | float,
                role: str) -> torch.Tensor:
        return cells + self.sigma * full_scale * self.standard_normal(cells, role)

    def extra_repr(self) -> str:
        return f"sigma={self.sigma}"
