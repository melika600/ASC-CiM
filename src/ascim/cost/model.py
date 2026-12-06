"""L4 analytic cost model: required bits, T_acc, latency, energy and area.

Precision chain (docs/overview.md §3): b_req per layer from the sweep results →
shortest T_acc with ENOB(fc, T_acc) ≥ b_req (:mod:`ascim.cost.enob`).

Latency of one pass = Σ_layers T_acc (the layers form one chain without
inter-layer registers); per inference × ``passes_per_inference``
(``configs/workloads.yaml``: KWS-TC 20 windows).

Energy per inference = passes × Σ_layers [ T · (n_readout·P_readout(fc) +
n_encoder·P_encoder(fc) + n_relu·P_relu + n_ref·P_ref_mirror)
+ V_read²·ΣG·duty·T + rows_driven·E_rowdrive·fc·T ] with

* ``charging = "pass"`` (main result): T = the whole pass latency Σ T_acc for
  every block. Without inter-layer registers a layer keeps streaming while the
  later layers accumulate, and the encoders run for the whole pass.
* ``charging = "layer"`` (lower bound): T = the layer's own T_acc.

Counts per layer: readouts = output columns (one per neuron, after the KCL
sum of a row split); encoders = inputs of the first layer only (hidden layers
are driven by the previous layer's streams); ReLUs = outputs of hidden
layers; reference mirrors = Scheme B tiles; rows driven = rows used over all
tiles of the layer. ΣG·duty = the stored conductances of the trained hardware
model times the mean row duty of their input streams
(:func:`conductance_sums`), reference columns included.

Area = tiles × (physical rows · physical cols · A_cell + cols · A_readout +
rows · A_encoder + A_ref_mirror in Scheme B).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ascim.cost.circuit import CircuitParams
from ascim.cost.column_current import row_duty
from ascim.cost.enob import EnobFit
from ascim.hw.model import HwMLP
from ascim.mapping.tiles import map_model
from ascim.utils.config import HardwareConfig, ModelSpec

ENERGY_TERMS = ("readout", "encoder", "relu", "ref_mirror", "cells", "rowdrive")
AREA_TERMS = ("cells", "readouts", "encoders", "ref_mirror")
CHARGING = ("pass", "layer")
# terms that use each assumed parameter (for the sensitivity sweep and its test)
PARAMETER_TERMS = {"p_readout": ("readout",), "p_encoder": ("encoder",), "p_relu": ("relu",),
                   "p_ref_mirror": ("ref_mirror",), "v_read": ("cells",),
                   "conductance": ("cells",), "e_rowdrive": ("rowdrive",),
                   "a_cell": ("cells",), "a_readout": ("readouts",),
                   "a_encoder": ("encoders",), "a_ref_mirror": ("ref_mirror",)}


# ------------------------------- required bits ------------------------------- #
@dataclass(frozen=True)
class BitRequirement:
    """Smallest b_out within ``tolerance`` of the scheme's b_out 8 point (and of float)."""

    scheme: str
    b_req: int
    swept: bool                        # False: no b_out sweep, b_req = the only evaluated value
    reference_bits: int
    reference_metric: float
    float_metric: float
    b_req_vs_float: int | None         # None: no point within tolerance of float
    tolerance: float
    points: tuple[tuple[int, float], ...]


def required_bits(rows: Sequence[dict[str, Any]], scheme: str, tolerance: float = 0.01,
                  reference_bits: int = 8) -> BitRequirement:
    """b_req of one scheme from the summary rows of a sweep (mean over seeds, after fine-tune).

    ``tolerance`` is in the metric's own unit (accuracy fraction or AUC):
    0.01 = 1 pp / 0.01 AUC. The reference is the b_out sweep point at
    ``reference_bits``, else the default point (it has b_out 8).
    """
    rows = [r for r in rows if r["scheme"] == scheme]
    sweep = {int(r["value"]): float(r["test_after_mean"]) for r in rows if r["effect"] == "b_out"}
    default = next(r for r in rows if r["point"] == "default")
    swept = bool(sweep)
    if reference_bits not in sweep:
        if int(default["b_out"]) != reference_bits:
            raise ValueError(f"scheme {scheme}: no point at b_out {reference_bits}")
        sweep[reference_bits] = float(default["test_after_mean"])
    float_metric = float(default["float_test"])
    reference = sweep[reference_bits]
    points = tuple(sorted(sweep.items()))
    b_req = min(b for b, m in points if reference - m <= tolerance + 1e-12)
    within_float = [b for b, m in points if float_metric - m <= tolerance + 1e-12]
    return BitRequirement(scheme, b_req, swept, reference_bits, reference, float_metric,
                          min(within_float) if within_float else None, tolerance, points)


# ------------------------------- layer counts -------------------------------- #
@dataclass(frozen=True)
class LayerCounts:
    """What one layer charges: blocks, driven rows and tiles."""

    name: str
    n_in: int
    n_out: int
    readouts: int
    encoders: int
    relus: int
    ref_mirrors: int
    rows_driven: int
    tiles: int


def layer_counts(spec: ModelSpec, scheme: str, hw: HardwareConfig) -> list[LayerCounts]:
    """Per-layer counts from the mapper (one partition helper for L1 and L2)."""
    mapping = map_model(spec, scheme, hw)
    out = []
    for i, (layer, lm) in enumerate(zip(spec.layers, mapping.layers, strict=True)):
        out.append(LayerCounts(
            name=layer.name, n_in=int(layer.n_in), n_out=int(layer.n_out),
            readouts=int(layer.n_out), encoders=int(layer.n_in) if i == 0 else 0,
            relus=int(layer.n_out) if layer.act == "relu" else 0,
            ref_mirrors=sum(1 for t in lm.tile_usage if t.ref_cols),
            rows_driven=sum(t.rows_used for t in lm.tile_usage), tiles=lm.tiles))
    return out


# ------------------------------ T_acc and latency ---------------------------- #
def layer_t_acc(fit: EnobFit, bits: Sequence[int]) -> list[tuple[float, bool]]:
    """Per layer (T_acc in ms, at the range floor); raises ``OutOfRange``."""
    return [(c.t_acc_ms, c.at_floor) for c in (fit.shortest_t_acc(b) for b in bits)]


def latency_ms(t_acc_ms: Sequence[float], passes: int) -> float:
    """Inference latency: Σ_layers T_acc (one chain, no inter-layer registers) × passes."""
    return float(sum(t_acc_ms)) * passes


# ---------------------------------- energy ----------------------------------- #
def energy_terms(layers: Sequence[LayerCounts], t_acc_ms: Sequence[float], fc_hz: float,
                 circuit: CircuitParams, g_sum_uS: Sequence[float], passes: int,  # noqa: N803
                 charging: str = "pass") -> dict[str, float]:
    """Energy per inference by term, in J (see the module docstring).

    ``g_sum_uS``: per layer Σ G·duty (µS) at the configured G_min / G_max; a
    ``conductance`` sensitivity factor on ``circuit`` scales it.
    """
    if charging not in CHARGING:
        raise ValueError(f"charging must be one of {list(CHARGING)}")
    if not len(layers) == len(t_acc_ms) == len(g_sum_uS):
        raise ValueError("one T_acc and one conductance sum per layer")
    t_pass = sum(t_acc_ms) * 1e-3
    g_scale = circuit.scale.get("conductance", 1.0)
    v = circuit["v_read"].si
    p_readout, p_encoder = circuit["p_readout"].at(fc_hz), circuit["p_encoder"].at(fc_hz)
    p_relu, p_ref = circuit["p_relu"].at(fc_hz), circuit["p_ref_mirror"].at(fc_hz)
    e_row = circuit["e_rowdrive"].si
    terms = dict.fromkeys(ENERGY_TERMS, 0.0)
    for layer, t_ms, g in zip(layers, t_acc_ms, g_sum_uS, strict=True):
        t = t_pass if charging == "pass" else t_ms * 1e-3
        terms["readout"] += layer.readouts * p_readout * t
        terms["encoder"] += layer.encoders * p_encoder * t
        terms["relu"] += layer.relus * p_relu * t
        terms["ref_mirror"] += layer.ref_mirrors * p_ref * t
        terms["cells"] += v * v * g * 1e-6 * g_scale * t
        terms["rowdrive"] += layer.rows_driven * e_row * fc_hz * t
    return {k: passes * e for k, e in terms.items()}


def cycles(t_acc_ms: Sequence[float], fc_hz: float, passes: int) -> float:
    """Modulator cycles per inference: fc × Σ T_acc × passes (stream energy ∝ cycles)."""
    return fc_hz * sum(t_acc_ms) * 1e-3 * passes


@torch.no_grad()
def conductance_sums(model: HwMLP, x: torch.Tensor, g_min_uS: float, g_max_uS: float,  # noqa: N803
                     encoding: str) -> list[float]:
    """Per layer Σ_cells G · E[duty] in µS for the inputs ``x`` (reference columns included).

    Same cell and duty model as :func:`ascim.cost.column_current.typical_currents`
    (stored conductances at σ = 0, G = G_min + stored value · (G_max − G_min);
    Scheme A: W⁺ row duty d, W⁻ row 1 − d; Scheme B: every tile's reference
    column with the duties of that tile's rows). Its sum over layers equals
    ``typical_currents(...).total_g_uS``.
    """
    if model.input_quant is None or any(layer.out_quant is None for layer in model.layers[:-1]):
        raise ValueError("conductance sums need b_in and b_out on: they define the streams")
    seen: list[torch.Tensor] = []
    handles = [layer.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach()))
               for layer in model.layers]
    was_training = model.training
    model.eval()
    model.set_chip(None)
    try:
        model(x)
    finally:
        for handle in handles:
            handle.remove()
    span = g_max_uS - g_min_uS
    sums = []
    for index, layer in enumerate(model.layers):
        u = seen[index] if index == 0 else seen[index] / model.layers[index - 1].out_quant.clip
        duty = row_duty(u, encoding, index == 0).mean(dim=0).double()        # [n_in]
        cells = {k: c.double() for k, c in layer.cells().items()}
        if layer.differential:
            scale = float(layer.w_absmax)
            g_plus = g_min_uS + cells["plus"] / scale * span
            g_minus = g_min_uS + cells["minus"] / scale * span
            total = float((g_plus * duty + g_minus * (1.0 - duty)).sum())
        else:
            total = float(((g_min_uS + cells["main"] * span) * duty).sum())
            reference = (g_min_uS + cells["reference"] * span) * duty        # [col blocks, n_in]
            p = layer.partition
            total += sum(float(reference[cb, i0:i1].sum())
                         for cb in range(len(p.col_blocks)) for i0, i1 in p.input_blocks)
        sums.append(total)
    model.train(was_training)
    return sums


# ------------------------------ divider check -------------------------------- #
def divider_ratio(i_col_uA: float, iref_a: float, input_fraction: float) -> float:  # noqa: N803
    """Current-divider ratio K = I_col,max / (input_fraction · Iref) (report only)."""
    return i_col_uA * 1e-6 / (input_fraction * iref_a)


# ----------------------------------- area ------------------------------------ #
def tile_area_um2(hw: HardwareConfig, scheme: str, circuit: CircuitParams) -> dict[str, float]:
    """Area of one tile by term (µm²) at ``hw``'s tile size."""
    sch = hw.scheme(scheme)
    rows, cols = hw.tile.rows, hw.tile.cols
    physical_rows = rows + hw.tile.redundancy_rows
    physical_cols = hw.tile.physical_cols(sch.ref_cols)
    return {"cells": physical_rows * physical_cols * circuit["a_cell"].si,
            "readouts": cols * circuit["a_readout"].si,
            "encoders": rows * circuit["a_encoder"].si,
            "ref_mirror": (1 if sch.ref_cols else 0) * circuit["a_ref_mirror"].si}


def model_area_um2(spec: ModelSpec, scheme: str, hw: HardwareConfig, circuit: CircuitParams,
                   ) -> dict[str, float]:
    """Area of a model by term (µm²): tiles × tile area at ``hw``'s tile size."""
    tiles = map_model(spec, scheme, hw).tiles
    return {k: tiles * v for k, v in tile_area_um2(hw, scheme, circuit).items()}
