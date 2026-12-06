"""Tile counts, per-tile usage and fit report for a model (L2 mapper, part 1).

Works from the layer specs in ``configs/models.yaml``; ONNX import: :mod:`ascim.mapping.onnx_import`.
All partitioning is delegated to :mod:`ascim.mapping.partition`.
"""

from __future__ import annotations

from dataclasses import dataclass

from ascim.mapping.partition import depthwise_partition, partition
from ascim.utils.config import (
    ROLE_REFERENCE_ONLY,
    HardwareConfig,
    LayerSpec,
    ModelSpec,
)


@dataclass(frozen=True)
class TileUsage:
    """Active part of one tile.

    ``row_block``/``col_block`` index the tile inside its layer (for depthwise
    layers ``row_block`` is the tile index and ``col_block`` is 0).
    ``cells_used`` is the number of programmed weight cells: rows × cols for
    dense layers, less for block-diagonal depthwise tiles.
    ``ref_cols`` is the number of reference columns (1 in Scheme B, 0 in A);
    each is an extra physical column and is active: count ``active_cols``,
    not ``cols_used``, when costing a tile.
    ``spare_cols_left`` = physical_cols − cols − ref_cols − redundancy_cols
    (0 for both schemes: redundancy spares are never used for references).
    """

    row_block: int
    col_block: int
    rows_used: int
    cols_used: int
    cells_used: int
    ref_cols: int
    spare_cols_left: int

    @property
    def active_cols(self) -> int:
        """Columns that carry current: weight columns plus reference columns."""
        return self.cols_used + self.ref_cols


@dataclass(frozen=True)
class LayerMapping:
    """Mapping of one layer under one scheme."""

    name: str
    type: str
    scheme: str
    tiles: int
    r: int | None
    c: int | None
    channels_per_tile: int | None
    weights: int
    positions: int
    tile_usage: tuple[TileUsage, ...]
    tile_cells: int

    @property
    def utilization(self) -> float:
        """Programmed cells divided by the logical cells of all tiles used."""
        return sum(t.cells_used for t in self.tile_usage) / (self.tiles * self.tile_cells)


@dataclass(frozen=True)
class ModelMapping:
    """Mapping of a whole model under one scheme."""

    model: str
    scheme: str
    role: str
    role_reason: str | None
    layers: tuple[LayerMapping, ...]
    physical_rows: int
    physical_cols: int

    @property
    def tiles(self) -> int:
        """Total tiles (no tile reuse inside a model)."""
        return sum(layer.tiles for layer in self.layers)

    @property
    def weights(self) -> int:
        """Total number of weights."""
        return sum(layer.weights for layer in self.layers)


@dataclass(frozen=True)
class FitEntry:
    """Tiles used against one fabric budget."""

    budget: int
    tiles: int
    fits: bool


@dataclass(frozen=True)
class FitReport:
    """Fit of one model and scheme against several tile budgets."""

    model: str
    scheme: str
    tiles: int
    role: str
    role_reason: str | None
    entries: tuple[FitEntry, ...]
    physical_rows: int
    physical_cols: int
    bias: str

    def fits(self, budget: int) -> bool:
        """Whether the model fits ``budget`` tiles, by tile count."""
        for entry in self.entries:
            if entry.budget == budget:
                return entry.fits
        raise KeyError(f"budget {budget} is not in this report")

    def describe(self) -> str:
        """One line: tiles, fit per budget, role, physical tile size (rows×cols), bias."""
        fit = [str(e.budget) for e in self.entries if e.fits]
        no_fit = [str(e.budget) for e in self.entries if not e.fits]
        parts = [f"{self.tiles} tiles"]
        if fit:
            parts.append(f"fits {', '.join(fit)} by count")
        if no_fit:
            parts.append(f"does not fit {', '.join(no_fit)}")
        if self.role == ROLE_REFERENCE_ONLY:
            parts.append(f"reference only ({self.role_reason})")
        else:
            parts.append(self.role)
        parts.append(f"physical tile {self.physical_rows}×{self.physical_cols}")
        parts.append(f"bias: {self.bias}")
        return ", ".join(parts)


# Report text per hardware.yaml bias.applied_at value. "column_offset_current"
# is an assumption pending confirmation (see the comment in hardware.yaml).
_BIAS_TEXT = {"column_offset_current": "column offset current (assumption)"}


def bias_location(hw: HardwareConfig) -> str:
    """Where bias is applied, from ``configs/hardware.yaml`` (``bias.applied_at``).

    Active rows never contain bias rows: the loader rejects
    ``bias.uses_crossbar_row: true``.
    """
    assert not hw.bias_uses_crossbar_row
    return _BIAS_TEXT[hw.bias_applied_at]


def bias_split_rule(hw: HardwareConfig) -> str:
    """How bias is applied in a row-split layer (``bias.split_layers``)."""
    assert hw.bias_split_layers == "once_per_output"
    return "added once per output column (row-tile 0 or the combiner), never per tile"


def map_layer(layer: LayerSpec, scheme: str, hw: HardwareConfig) -> LayerMapping:
    """Map one layer spec to tiles under ``scheme`` (``"A"`` or ``"B"``)."""
    tile_cells = hw.tile.rows * hw.tile.cols
    ref = hw.scheme(scheme).ref_cols
    spare = hw.physical_cols(scheme) - hw.tile.cols - ref - hw.tile.redundancy_cols
    if layer.type == "depthwise":
        assert layer.channels is not None and layer.rows_per_channel is not None
        dw = depthwise_partition(layer.channels, layer.rows_per_channel, scheme, hw)
        usage = tuple(
            TileUsage(i, 0, dw.rows_used(i), dw.cols_used(i), dw.rows_used(i), ref, spare)
            for i in range(dw.tiles)
        )
        return LayerMapping(
            name=layer.name, type=layer.type, scheme=dw.scheme, tiles=dw.tiles,
            r=None, c=None, channels_per_tile=dw.channels_per_tile,
            weights=layer.weights, positions=layer.positions,
            tile_usage=usage, tile_cells=tile_cells,
        )
    # dense and conv_im2col: one logical n_in × n_out matrix
    assert layer.n_in is not None and layer.n_out is not None
    p = partition(layer.n_in, layer.n_out, scheme, hw)
    usage = tuple(
        TileUsage(i, j, p.rows_used(i), p.cols_used(j), p.rows_used(i) * p.cols_used(j),
                  ref, spare)
        for i in range(p.r)
        for j in range(p.c)
    )
    return LayerMapping(
        name=layer.name, type=layer.type, scheme=p.scheme, tiles=p.tiles,
        r=p.r, c=p.c, channels_per_tile=None,
        weights=layer.weights, positions=layer.positions,
        tile_usage=usage, tile_cells=tile_cells,
    )


def map_model(model: ModelSpec, scheme: str, hw: HardwareConfig) -> ModelMapping:
    """Map every layer of ``model`` under ``scheme``."""
    return ModelMapping(
        model=model.name,
        scheme=hw.scheme(scheme).key,
        role=model.role,
        role_reason=model.role_reason,
        layers=tuple(map_layer(layer, scheme, hw) for layer in model.layers),
        physical_rows=hw.tile.physical_rows,
        physical_cols=hw.physical_cols(scheme),
    )


def fit_report(mapping: ModelMapping, hw: HardwareConfig) -> FitReport:
    """Compare a mapping with the fabric budgets. Never raises for a model that does not fit."""
    budgets = hw.fabric.budgets
    tiles = mapping.tiles
    return FitReport(
        model=mapping.model,
        scheme=mapping.scheme,
        tiles=tiles,
        role=mapping.role,
        role_reason=mapping.role_reason,
        entries=tuple(FitEntry(b, tiles, tiles <= b) for b in budgets),
        physical_rows=mapping.physical_rows,
        physical_cols=mapping.physical_cols,
        bias=bias_location(hw),
    )
