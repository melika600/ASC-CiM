"""Conductance levels of the crossbar cells (docs/spec.md §3, "Weight levels").

Physical cell: G = G_min + level·ΔG, levels 0 … n − 1. The functions here work
on the cell value above G_min, in [0, w_max_cell] (G_min is added by
``CrossbarLinear.conductances``; it cancels in both schemes):

- Scheme A: W+ and W− each have 2^b_w uniform levels on [0, w_absmax] (0
  included). The signed weight W+ − W− then has 2·2^b_w − 1 levels.
- Scheme B: W' has 2^b_w − 1 uniform levels on [0, 1], so 0.5 (zero weight) is
  exact; the signed weight has the same 2^b_w − 1 levels. For b_w = 1 the
  levels are {0, 1}: binary ±w_absmax, no zero level (2 signed levels).
  Option ``levels_b="full"``: 2^b_w levels on [0, 1]; the reference (0.5)
  then lies between two levels and no weight is exactly zero.
"""

from __future__ import annotations

import torch


def cell_levels(scheme: str, b_w: int, levels_b: str = "odd") -> int:
    """Levels of one stored cell value."""
    if scheme == "A":
        return 2 ** b_w
    if scheme == "B":
        return 2 ** b_w if (b_w == 1 or levels_b == "full") else 2 ** b_w - 1
    raise ValueError(f"unknown scheme {scheme!r}")


def signed_levels(scheme: str, b_w: int, levels_b: str = "odd") -> int:
    """Effective number of levels of the signed weight."""
    return 2 * 2 ** b_w - 1 if scheme == "A" else cell_levels(scheme, b_w, levels_b)


def quantize_cells(cells: torch.Tensor, full_scale: torch.Tensor | float,
                   levels: int) -> torch.Tensor:
    """Quantize cell values to ``levels`` uniform levels on [0, full_scale].

    Straight-through gradient. Ties round up (a Scheme B zero weight at
    b_w = 1 becomes +w_absmax).
    """
    full_scale = torch.as_tensor(full_scale, dtype=cells.dtype, device=cells.device)
    clipped = torch.maximum(torch.minimum(cells, full_scale), torch.zeros_like(full_scale))
    index = torch.floor(clipped * (levels - 1) / full_scale + 0.5)
    rounded = index * full_scale / (levels - 1)   # index·fs/(n−1): 0.5 is exact for odd n
    return clipped + (rounded - clipped).detach()


def mse_weight_scale(weights: torch.Tensor, differential: bool, levels: int, points: int,
                     min_fraction: float) -> torch.Tensor:
    """The weight scale s that minimizes ‖W − Q_s(W)‖² for a scheme's level grid.

    Candidates: ``points`` values from ``min_fraction · max|W|`` to ``max|W|``.
    ``Q_s`` saturates at ±s and rounds to the grid:

    - differential (Scheme A): abs(W) on ``levels`` uniform levels of [0, s];
    - offset (Scheme B): W' = W/(2s) + 0.5 on ``levels`` uniform levels of
      [0, 1], i.e. W on ``levels`` levels of [−s, s]. With 2 levels
      (b_w = 1) every weight becomes ±s and the optimum is s = mean abs(W).
    """
    w = weights.detach().flatten()
    top = w.abs().max()
    if not bool(top > 0):
        return top
    scale = (torch.linspace(min_fraction, 1.0, points, device=w.device, dtype=w.dtype)
             * top)[:, None]
    if differential:
        magnitude = torch.minimum(w.abs()[None, :], scale)
        rounded = torch.floor(magnitude * (levels - 1) / scale + 0.5) * scale / (levels - 1)
        error = (w.abs()[None, :] - rounded).pow(2).sum(dim=1)
    else:
        cell = torch.clamp(w[None, :] / (2.0 * scale) + 0.5, 0.0, 1.0)
        rounded = torch.floor(cell * (levels - 1) + 0.5) / (levels - 1)
        error = (w[None, :] - 2.0 * scale * (rounded - 0.5)).pow(2).sum(dim=1)
    return scale[error.argmin(), 0]
