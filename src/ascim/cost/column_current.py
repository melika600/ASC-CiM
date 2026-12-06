"""Column-current check per tile.

Worst case: every input of a column fully on at G_max, ``inputs × G_max ×
V_read``. In Scheme A the W⁺ and W⁻ rows of a pair are driven by complementary
streams (duty d and 1 − d), so a pair conducts at most max(G⁺, G⁻) ≤ G_max: the
bound counts one G_max per input, as in Scheme B. The value with both rows of
every pair on (``rows × G_max``) is kept only as a labelled upper bound.
Typical: the stored conductances of a trained hardware model and the mean
row duty of its input streams. For a row-split layer the partial currents of
the row tiles add up at the M8/KCL combiner; that combined current is the
binding one (one readout per output column).

Inputs come from ``configs/hardware.yaml`` (``device.g_lrs_uS``,
``device.g_hrs_uS``, ``circuit.*``). A missing value is never replaced: the
quantity that needs it is ``None`` ("not evaluated") and is listed in
``missing``. Conductances are in µS, voltages in V, currents in µA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from ascim.hw.model import HwMLP
from ascim.mapping.tiles import ModelMapping
from ascim.utils.config import STREAM_ENCODINGS, HardwareConfig

NOT_EVALUATED = "not evaluated"


def current_limit_uA(hw: HardwareConfig) -> float | None:  # noqa: N802
    """Largest column current the modulator accepts: ``modulator_i_max / current_scale``."""
    c = hw.circuit
    if c.modulator_i_max is None or c.current_scale is None:
        return None
    return c.modulator_i_max / c.current_scale


def missing_inputs(hw: HardwareConfig, typical: bool = False) -> list[str]:
    """``hardware.yaml`` keys that are still TODO for the worst-case (or typical) check."""
    values = {"device.g_lrs_uS": hw.device.g_lrs_uS, "device.g_hrs_uS": hw.device.g_hrs_uS,
              "circuit.v_read": hw.circuit.v_read,
              "circuit.modulator_i_max": hw.circuit.modulator_i_max,
              "circuit.current_scale": hw.circuit.current_scale}
    if typical:
        values["circuit.stream_encoding"] = hw.circuit.stream_encoding
    return [key for key, value in values.items() if value is None]


def _times(value: float | None, factor: float | None) -> float | None:
    return None if value is None or factor is None else value * factor


def _exceeds(current: float | None, limit: float | None) -> bool | None:
    return None if current is None or limit is None else current > limit


@dataclass(frozen=True)
class TileCurrent:
    """Currents of one tile: its weight columns and (Scheme B) its reference column."""

    layer: str
    row_block: int
    col_block: int
    rows_per_column: int               # physical rows connected to one column in this tile
    inputs_per_column: int             # rows / rows_per_input: the pairs (A) or cells (B)
    g_column_uS: float | None          # noqa: N815  inputs × G_max (physical bound)
    i_column_uA: float | None          # noqa: N815
    g_both_rows_uS: float | None       # noqa: N815  rows × G_max: upper bound, both rows of a pair on
    g_reference_uS: float | None       # noqa: N815  0 in Scheme A
    i_reference_uA: float | None       # noqa: N815
    exceeds_limit: bool | None


@dataclass(frozen=True)
class CombinedCurrent:
    """Current of one output column after the M8/KCL combiner: the binding value."""

    layer: str
    col_block: int
    row_tiles: int
    rows_per_column: int
    inputs_per_column: int
    g_uS: float | None                 # noqa: N815  inputs × G_max (physical bound)
    i_uA: float | None                 # noqa: N815
    g_both_rows_uS: float | None       # noqa: N815  rows × G_max: upper bound, both rows of a pair on
    exceeds_limit: bool | None


@dataclass(frozen=True)
class ColumnCurrents:
    """Column currents of one model under one scheme and tile size."""

    model: str
    scheme: str
    tile_size: int
    kind: str                           # "worst_case" or "typical"
    tiles: tuple[TileCurrent, ...]
    combined: tuple[CombinedCurrent, ...]
    total_g_uS: float | None            # noqa: N815  all active columns of all tiles, incl. reference
    total_i_uA: float | None            # noqa: N815
    limit_uA: float | None              # noqa: N815
    missing: tuple[str, ...]

    @property
    def max_tile_column_uA(self) -> float | None:  # noqa: N802
        """Largest per-tile column current."""
        values = [t.i_column_uA for t in self.tiles]
        return None if not values or any(v is None for v in values) else max(values)

    @property
    def max_combined_uA(self) -> float | None:  # noqa: N802
        """Largest combined column current (binding)."""
        values = [c.i_uA for c in self.combined]
        return None if not values or any(v is None for v in values) else max(values)

    @property
    def max_combined_g_uS(self) -> float | None:  # noqa: N802
        """Largest combined column conductance."""
        values = [c.g_uS for c in self.combined]
        return None if not values or any(v is None for v in values) else max(values)

    @property
    def max_tile_column_g_uS(self) -> float | None:  # noqa: N802
        """Largest per-tile column conductance."""
        values = [t.g_column_uS for t in self.tiles]
        return None if not values or any(v is None for v in values) else max(values)

    @property
    def max_combined_both_rows_g_uS(self) -> float | None:  # noqa: N802
        """Largest combined conductance with both rows of every pair on (upper bound)."""
        values = [c.g_both_rows_uS for c in self.combined]
        return None if not values or any(v is None for v in values) else max(values)

    @property
    def flagged(self) -> int | None:
        """Combined columns above the limit; ``None`` if not evaluated."""
        flags = [c.exceeds_limit for c in self.combined]
        return None if not flags or any(f is None for f in flags) else sum(flags)


def worst_case_currents(mapping: ModelMapping, hw: HardwareConfig) -> ColumnCurrents:
    """Worst-case column currents of ``mapping``: every input of a column fully on at G_max.

    Per tile column: ``inputs × G_max × V_read`` with ``inputs`` = the
    crossbar rows of that column in the tile divided by ``rows_per_input``
    (a Scheme A pair conducts at most one G_max: complementary streams).
    ``g_both_rows_uS`` = ``rows × G_max`` is the upper bound with both rows
    of every pair on. Scheme B reference column: ``rows × (G_min + G_max)/2
    × V_read``. Combined: the sum over the row tiles of a column block.
    """
    k = hw.scheme(mapping.scheme).rows_per_input
    g_max, g_min, v = hw.device.g_lrs_uS, hw.device.g_hrs_uS, hw.circuit.v_read
    g_ref = None if g_max is None or g_min is None else 0.5 * (g_max + g_min)
    limit = current_limit_uA(hw)
    tiles, combined = [], []
    total: float | None = 0.0
    for layer in mapping.layers:
        per_block: dict[int, list[int]] = {}
        for t in layer.tile_usage:
            # depthwise tiles are block-diagonal: a column sees only its own kernel rows
            rows = t.rows_used if layer.r is not None else t.rows_used // t.cols_used
            g_col = _times(g_max, rows // k)
            g_reference = 0.0 if not t.ref_cols else _times(g_ref, t.rows_used)
            i_col = _times(g_col, v)
            tiles.append(TileCurrent(layer.name, t.row_block, t.col_block, rows, rows // k,
                                     g_col, i_col, _times(g_max, rows),
                                     g_reference, _times(g_reference, v),
                                     _exceeds(i_col, limit)))
            if total is not None:
                total = (None if g_col is None or g_reference is None
                         else total + g_col * t.cols_used + g_reference * t.ref_cols)
            key = t.col_block if layer.r is not None else t.row_block
            per_block.setdefault(key, []).append(rows)
        for block, rows_list in per_block.items():
            rows = sum(rows_list)
            g = _times(g_max, rows // k)
            combined.append(CombinedCurrent(layer.name, block, len(rows_list), rows, rows // k, g,
                                            _times(g, v), _times(g_max, rows),
                                            _exceeds(_times(g, v), limit)))
    return ColumnCurrents(mapping.model, mapping.scheme, hw.tile.rows, "worst_case",
                          tuple(tiles), tuple(combined), total, _times(total, v), limit,
                          tuple(missing_inputs(hw)))


def row_duty(u: torch.Tensor, encoding: str, first_layer: bool) -> torch.Tensor:
    """Row-on duty of a stream value ``u`` (input: [−1, 1]; after the Stream ReLU: [0, 1]).

    ``bipolar``: duty = (1 + u)/2 on every layer. ``unipolar``: duty =
    (1 + u)/2 at the input and duty = u after the Stream ReLU.
    """
    if encoding not in STREAM_ENCODINGS:
        raise ValueError(f"stream encoding must be one of {list(STREAM_ENCODINGS)}, got {encoding!r}")
    if encoding == "bipolar" or first_layer:
        return 0.5 * (1.0 + u)
    return u


@torch.no_grad()
def typical_currents(model: HwMLP, x: torch.Tensor, hw: HardwareConfig, name: str,
                     encoding: str | None = None) -> ColumnCurrents:
    """Typical column currents of a trained hardware model on the inputs ``x``.

    Column current = V_read · Σ_rows E[duty_i] · G_ij with the stored cell
    conductances (σ = 0, the model's level grid) and the mean duty of every
    input stream over ``x`` (all windows of a windowed workload). Scheme A:
    the W⁺ row conducts with duty d and the W⁻ row with 1 − d. Scheme B: the
    reference column carries Σ d_i · G_ref. Per tile and combined values are
    the maximum over the columns of the tile / column block.

    ``encoding`` defaults to ``circuit.stream_encoding``; if that is TODO the
    result has no values (``missing`` names the key). Needs ``b_in`` and
    ``b_out`` on (the streams are defined by the conversions).
    """
    encoding = encoding or hw.circuit.stream_encoding
    g_max, g_min, v = hw.device.g_lrs_uS, hw.device.g_hrs_uS, hw.circuit.v_read
    limit = current_limit_uA(hw)
    missing = tuple(k for k in missing_inputs(hw, typical=True)
                    if not (k == "circuit.stream_encoding" and encoding))
    size = hw.tile.rows
    if encoding is None or g_max is None or g_min is None:
        return ColumnCurrents(name, model.scheme, size, "typical", (), (), None, None, limit,
                              missing)
    if model.input_quant is None or any(layer.out_quant is None for layer in model.layers[:-1]):
        raise ValueError("typical currents need b_in and b_out on: they define the streams")
    seen: list[torch.Tensor] = []
    handles = [layer.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach()))
               for layer in model.layers]
    was_training = model.training
    model.eval()
    model.set_chip(None)
    model(x)
    for handle in handles:
        handle.remove()
    tiles, combined = [], []
    total = 0.0
    for index, layer in enumerate(model.layers):
        u = seen[index] if index == 0 else seen[index] / model.layers[index - 1].out_quant.clip
        duty = row_duty(u, encoding, index == 0).mean(dim=0).double()        # [n_in]
        cells = {k: c.double() for k, c in layer.cells().items()}
        span = g_max - g_min
        if layer.differential:
            scale = float(layer.w_absmax)
            g_plus = g_min + cells["plus"] / scale * span                    # [n_out, n_in]
            g_minus = g_min + cells["minus"] / scale * span
            per_input = g_plus * duty + g_minus * (1.0 - duty)
            reference = None
        else:
            per_input = (g_min + cells["main"] * span) * duty
            reference = (g_min + cells["reference"] * span) * duty           # [col blocks, n_in]
        p = layer.partition
        for cb, (c0, c1) in enumerate(p.col_blocks):
            column_total = torch.zeros(c1 - c0, dtype=torch.float64, device=per_input.device)
            for rb, (i0, i1) in enumerate(p.input_blocks):
                g_cols = per_input[c0:c1, i0:i1].sum(dim=1)                  # per column of the tile
                column_total += g_cols
                g_col = float(g_cols.max())
                g_reference = 0.0 if reference is None else float(reference[cb, i0:i1].sum())
                tiles.append(TileCurrent(f"L{index + 1}", rb, cb, p.rows_used(rb), i1 - i0, g_col,
                                         _times(g_col, v), None,
                                         g_reference, _times(g_reference, v),
                                         _exceeds(_times(g_col, v), limit)))
                total += float(g_cols.sum()) + g_reference
            g = float(column_total.max())
            combined.append(CombinedCurrent(f"L{index + 1}", cb, p.r, p.n_in * p.rows_per_input,
                                            p.n_in, g, _times(g, v), None,
                                            _exceeds(_times(g, v), limit)))
    model.train(was_training)
    return ColumnCurrents(name, model.scheme, size, "typical", tuple(tiles), tuple(combined),
                          total, _times(total, v), limit, missing)


def as_text(value: Any, digits: int = 1) -> str:
    """A number for a report table, or "not evaluated"."""
    if value is None:
        return NOT_EVALUATED
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)
