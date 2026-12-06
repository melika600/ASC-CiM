"""Scheme A and Scheme B crossbar linear layers (L1).

Order of operations in one layer (docs/spec.md §2, §3; tested):

1. KCL sum over all row blocks of the layer (lossless: the partial sums of a
   row-split layer are combined before any conversion).
2. + bias, once per output column (a column offset current; no crossbar row).
3. Signed symmetric output quantizer, 2^b_out − 1 levels (one conversion per
   layer, on the combined column).
4. Stream ReLU — hidden layers only; it is a separate module after the layer.

Stored cell values, per layer (``w_absmax`` = max \\|W\\| of the layer, detached,
recomputed every training step and frozen in eval):

- Scheme A: W+ = max(W, 0), W− = max(−W, 0), each in [0, w_absmax];
  ``w_max_cell = w_absmax``. Rows 2i / 2i+1 hold W+ / W− of input i; the W−
  row is driven by the inverted stream, so the column current is x·(W+ − W−).
- Scheme B: W' = W / (2·w_absmax) + c in [0, 1] (c = 0.5); ``w_max_cell = 1``.
  Every tile has one reference column storing c (never quantized). Its output
  over the tile's rows is subtracted from every column of that tile:
  y = 2·w_absmax · Σ_tiles (x·W' − x·c_ref).

Physical cell (``device.g_on_off_ratio`` in ``hardware.yaml``):
G = G_min + level·ΔG, with G_max / G_min = ratio. In units of the cell range
(G_max − G_min = ``w_max_cell``), G_min = w_max_cell / (ratio − 1). G_min is
the same in every cell, so it cancels: in Scheme A in G+ − G−, in Scheme B
against the reference column, which sits at G_min + c·(G_max − G_min). The
layer therefore computes with the cell values above G_min
(:meth:`CrossbarLinear.cells`); :meth:`CrossbarLinear.conductances` adds G_min
back. ``ratio = inf`` is the ideal cell (G_min = 0).

Cell effects, in this order: level quantization → additive noise (σ relative
to the cell range G_max − G_min) → clamp at physical zero conductance, G ≥ 0,
i.e. cell value ≥ −G_min (modeling assumption ``noise.clamp`` in
``hardware.yaml``; no clamp at G_min and no upper clamp).

``w_absmax`` is the layer's weight scale. ``weight_range`` selects it: ``"mse"``
(the scale minimizing ‖W − Q(W)‖² for the scheme's level grid, the
``hardware.yaml`` default; equal to max \\|W\\| when ``b_w`` is off), ``"max"``
(max \\|W\\|) or ``"percentile"``. Weights beyond the scale saturate at the cell
range. It is recomputed from the latent weights on every training forward pass.

The tile partition comes from :func:`ascim.mapping.partition.partition`, the
helper the L2 mapper uses.

With every cell effect off (``b_w`` and ``sigma`` off) the layer computes
``x·Wᵀ`` directly, so it is bit-identical to the float layer. The scheme
arithmetic can still be exercised with ``kcl_sum(x, through_cells=True)``; it
equals ``x·Wᵀ`` up to float round-off.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional

from ascim.hw.effects import HwEffects
from ascim.hw.noise import AdditiveGaussianNoise, CellNoise
from ascim.hw.quant import OutputQuantizer, abs_percentile
from ascim.hw.weights import cell_levels, mse_weight_scale, quantize_cells, signed_levels
from ascim.mapping.partition import TilePartition, partition
from ascim.utils.config import HardwareConfig

_TINY = 1e-12


class CrossbarLinear(nn.Module):
    """A dense layer on crossbar tiles, Scheme ``"A"`` or ``"B"``.

    ``weight`` and ``bias`` have the shapes of ``nn.Linear``. ``input_scale``
    (first layer only) is the folded input clip: the cells store
    ``W · diag(input_scale)``.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        scheme: str,
        hw: HardwareConfig,
        effects: HwEffects,
        *,
        layer_index: int = 0,
        quantize_output: bool = True,
        clip_init: float | None = None,
        input_scale: torch.Tensor | None = None,
        noise: CellNoise | None = None,
    ) -> None:
        super().__init__()
        self.n_in, self.n_out, self.scheme = n_in, n_out, scheme
        self.effects, self.layer_index = effects, layer_index
        self.partition: TilePartition = partition(n_in, n_out, scheme, hw)
        scheme_cfg = hw.scheme(scheme)
        self.offset_c = scheme_cfg.offset_c if scheme_cfg.reference_column else None
        if scheme_cfg.reference_column and self.offset_c is None:
            raise ValueError(f"scheme {scheme}: reference column without offset_c")
        if scheme_cfg.rows_per_input not in (1, 2):
            raise ValueError(f"scheme {scheme}: unsupported rows_per_input")
        self.differential = scheme_cfg.rows_per_input == 2
        self.g_on_off_ratio = hw.device.g_on_off_ratio
        self.g_min_fraction = hw.device.g_min_fraction    # G_min / (G_max − G_min)
        if self.differential == scheme_cfg.reference_column:
            raise ValueError(f"scheme {scheme}: need either differential rows or a reference column")

        self.weight = nn.Parameter(torch.empty(n_out, n_in))
        self.bias = nn.Parameter(torch.zeros(n_out))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)
        self.register_buffer("w_absmax", torch.tensor(0.0))
        self.register_buffer("input_scale", None if input_scale is None
                             else input_scale.detach().clone().float())
        # column -> column block: the tile (and reference column) a column belongs to
        col_tile = torch.zeros(n_out, dtype=torch.long)
        for j, (start, stop) in enumerate(self.partition.col_blocks):
            col_tile[start:stop] = j
        self.register_buffer("col_tile", col_tile, persistent=False)

        cfg = hw.hw_effects
        self._mse_search = cfg.mse_search
        self.out_quant = (OutputQuantizer(effects.b_out, cfg.clip.ema_momentum,
                                          cfg.clip.percentile, clip_init, effects.clip_mode,
                                          cfg.mse_search.points, cfg.mse_search.min_fraction)
                          if effects.b_out is not None and quantize_output else None)
        self.clip_init = clip_init if self.out_quant is not None else None
        if noise is None and effects.noisy:
            noise = AdditiveGaussianNoise(float(effects.sigma), layer_index)
        self.noise = noise
        self.clamp_counts: dict[str, tuple[int, int]] = {}   # role -> (clamped, cells), last forward
        self.refresh_w_absmax()

    # ------------------------------------------------------------------ cells
    @property
    def cell_effects(self) -> bool:
        """True if level quantization or noise acts on the cells."""
        return self.effects.b_w is not None or self.noise is not None

    def effective_weight(self) -> torch.Tensor:
        """The weights the cells encode: ``W · diag(input_scale)``."""
        return self.weight if self.input_scale is None else self.weight * self.input_scale

    @torch.no_grad()
    def refresh_w_absmax(self) -> None:
        """Set ``w_absmax`` from the current weights."""
        w = self.effective_weight()
        mode, b_w = self.effects.weight_range, self.effects.b_w
        if mode == "percentile":
            full_scale = abs_percentile(w, self.effects.weight_percentile)
        elif mode == "mse" and b_w is not None:
            levels = cell_levels(self.scheme, b_w, self.effects.b_w_levels_b)
            full_scale = mse_weight_scale(w, self.differential, levels, self._mse_search.points,
                                          self._mse_search.min_fraction)
        else:                       # "max"; also "mse" without level quantization (no error to trade)
            full_scale = w.abs().max()
        self.w_absmax.copy_(full_scale.clamp_min(_TINY))

    def _noisy(self, cells: torch.Tensor, full_scale: torch.Tensor | float,
               role: str) -> torch.Tensor:
        """Noise, then clamp at G = 0 (cell value −G_min); records the clamped fraction."""
        if self.noise is None:
            return cells
        noisy = self.noise(cells, full_scale, role)
        floor = torch.as_tensor(-self.g_min_fraction * full_scale, dtype=noisy.dtype,
                                device=noisy.device)
        with torch.no_grad():
            self.clamp_counts[role] = (int((noisy < floor).sum()), noisy.numel())
        return torch.maximum(noisy, floor)

    def cells(self) -> dict[str, torch.Tensor]:
        """Stored cell values above G_min, after quantization, noise and clamp.

        Scheme A: ``plus`` and ``minus`` ``[n_out, n_in]`` in weight units.
        Scheme B: ``main`` ``[n_out, n_in]`` and ``reference``
        ``[column blocks, n_in]`` in W' units. Reference cell ``[j, r]`` is
        the cell of row ``r`` in the reference column of the tile (row block
        of ``r``, column block ``j``): every tile has its own reference cells.
        """
        if self.training:
            self.refresh_w_absmax()
        w, w_absmax, b_w = self.effective_weight(), self.w_absmax, self.effects.b_w
        if self.effects.weight_range != "max":
            w = torch.maximum(torch.minimum(w, w_absmax), -w_absmax)   # saturate
        levels = None if b_w is None else cell_levels(self.scheme, b_w, self.effects.b_w_levels_b)
        self.clamp_counts = {}
        if self.differential:
            plus, minus = functional.relu(w), functional.relu(-w)
            if levels is not None:
                plus = quantize_cells(plus, w_absmax, levels)
                minus = quantize_cells(minus, w_absmax, levels)
            return {"plus": self._noisy(plus, w_absmax, "main"),
                    "minus": self._noisy(minus, w_absmax, "minus")}
        main = w / (2.0 * w_absmax) + self.offset_c
        if levels is not None:
            main = quantize_cells(main, 1.0, levels)
        reference = w.new_full((self.partition.c, self.n_in), float(self.offset_c))
        return {"main": self._noisy(main, 1.0, "main"),
                "reference": self._noisy(reference, 1.0, "ref")}

    def conductances(self) -> dict[str, torch.Tensor]:
        """Physical cell conductances: :meth:`cells` plus G_min, in the same units.

        All values are >= 0. Scheme B's reference cells sit at
        G_min + c·(G_max − G_min) (plus noise).
        """
        full_scale = self.w_absmax if self.differential else 1.0
        g_min = self.g_min_fraction * full_scale
        return {role: values + g_min for role, values in self.cells().items()}

    # ---------------------------------------------------------------- forward
    def kcl_sum(self, x: torch.Tensor, through_cells: bool | None = None) -> torch.Tensor:
        """Column sums of the whole layer (all row blocks), without bias.

        ``through_cells`` defaults to :attr:`cell_effects`; ``False`` computes
        ``x·Wᵀ`` directly.
        """
        if through_cells is None:
            through_cells = self.cell_effects
        if not through_cells:
            return functional.linear(x, self.effective_weight())
        cells = self.cells()
        if self.differential:
            # x drives the W+ row, the inverted stream drives the W− row
            return functional.linear(x, cells["plus"]) + functional.linear(-x, cells["minus"])
        reference = functional.linear(x, cells["reference"])          # [batch, column blocks]
        return 2.0 * self.w_absmax * (functional.linear(x, cells["main"])
                                      - reference[..., self.col_tile])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """KCL sum → + bias → output quantizer (ReLU is applied by the caller)."""
        if self.cell_effects:
            pre = self.kcl_sum(x) + self.bias
        else:  # same fused operation as nn.Linear, so "all effects off" is bit-identical to float
            pre = functional.linear(x, self.effective_weight(), self.bias)
        return pre if self.out_quant is None else self.out_quant(pre)

    # ---------------------------------------------------------------- reports
    def clamped_fraction(self) -> dict[str, float]:
        """Fraction of noisy cells clamped at G = 0 in the last forward pass, per role and total."""
        if not self.clamp_counts:
            return {}
        out = {role: clamped / max(cells, 1) for role, (clamped, cells) in self.clamp_counts.items()}
        total = sum(cells for _, cells in self.clamp_counts.values())
        out["all"] = sum(clamped for clamped, _ in self.clamp_counts.values()) / max(total, 1)
        return out

    def summary(self) -> dict[str, Any]:
        """Layer facts for reports: tiles, scales, level counts, clip, clamping."""
        b_w, q = self.effects.b_w, self.out_quant
        return {
            "layer": f"L{self.layer_index + 1}", "scheme": self.scheme,
            "n_in": self.n_in, "n_out": self.n_out,
            "tiles": self.partition.tiles, "row_tiles": self.partition.r,
            "col_tiles": self.partition.c,
            "reference_columns": self.partition.tiles if not self.differential else 0,
            "w_absmax": float(self.w_absmax),
            "w_scale_over_max": float(self.w_absmax / self.effective_weight().detach().abs().max()
                                      .clamp_min(_TINY)),
            "w_max_cell": float(self.w_absmax) if self.differential else 1.0,
            "weight_range": self.effects.weight_range,
            "g_on_off_ratio": self.g_on_off_ratio,
            "g_min_over_cell_range": self.g_min_fraction,
            "b_w": b_w,
            "b_w_levels_B": None if self.differential else self.effects.b_w_levels_b,
            "cell_levels": (None if b_w is None
                            else cell_levels(self.scheme, b_w, self.effects.b_w_levels_b)),
            "signed_weight_levels": (None if b_w is None else signed_levels(
                self.scheme, b_w, self.effects.b_w_levels_b)),
            "sigma": self.effects.sigma if self.noise is not None else None,
            "b_out": None if q is None else q.bits,
            "output_levels": None if q is None else q.levels,
            "clip_mode": None if q is None else q.mode,
            "clip_init": self.clip_init,
            "clip": None if q is None else float(q.clip),
            "output_std": None if q is None or q.last_std is None else float(q.last_std),
            "fraction_at_clip": (None if q is None or q.last_fraction_at_clip is None
                                 else float(q.last_fraction_at_clip)),
            "clamped_fraction": self.clamped_fraction(),
        }

    def extra_repr(self) -> str:
        return (f"{self.n_in} -> {self.n_out}, scheme={self.scheme}, "
                f"tiles={self.partition.r}x{self.partition.c}")
