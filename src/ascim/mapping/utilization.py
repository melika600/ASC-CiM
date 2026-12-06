"""Tile utilization classes and input/readout counts of a mapping."""

from __future__ import annotations

from dataclasses import dataclass

from ascim.mapping.tiles import ModelMapping
from ascim.utils.config import HardwareConfig, ModelSpec

CLASSES = ("full", "half", "sparse")


@dataclass(frozen=True)
class UtilizationSummary:
    """Utilization of one model under one scheme and tile size.

    A tile's fraction is programmed weight cells / logical cells
    (``rows × cols``; reference and spare cells excluded). ``full``, ``half``
    and ``sparse`` count the tiles per class (thresholds: ``utilization`` in
    ``hardware.yaml``). ``physical_utilization`` = weight cells /
    (tiles × physical rows × physical cols of the scheme).
    """

    model: str
    scheme: str
    tile_size: int
    tiles: int
    full: int
    half: int
    sparse: int
    weight_cells: int
    logical_utilization: float
    physical_utilization: float


def utilization_summary(mapping: ModelMapping, hw: HardwareConfig) -> UtilizationSummary:
    """Classify every tile of ``mapping`` (made with the same ``hw``)."""
    counts = dict.fromkeys(CLASSES, 0)
    cells = 0
    tile_cells = hw.tile.rows * hw.tile.cols
    for layer in mapping.layers:
        for tile in layer.tile_usage:
            counts[hw.utilization.classify(tile.cells_used / tile_cells)] += 1
            cells += tile.cells_used
    tiles = mapping.tiles
    return UtilizationSummary(
        model=mapping.model, scheme=mapping.scheme, tile_size=hw.tile.rows, tiles=tiles,
        full=counts["full"], half=counts["half"], sparse=counts["sparse"], weight_cells=cells,
        logical_utilization=cells / (tiles * tile_cells),
        physical_utilization=cells / (tiles * mapping.physical_rows * mapping.physical_cols),
    )


@dataclass(frozen=True)
class IoCounts:
    """Modulator and driver counts of a mapping.

    ``input_encoders``: inputs of the first layer only (one stream encoder
    per model input; hidden layers take their streams from the readouts of
    the previous layer). ``row_drivers``: physical crossbar rows that carry
    a stream, summed over all tiles (both rows of a Scheme A pair; a
    column-split layer drives the rows of every column tile). ``readouts``:
    one per output column of every layer, after the M8/KCL combiner (Σ n_out
    over the layers: the same for both schemes and every tile size).
    ``readouts_per_tile``: the alternative with one readout per tile column
    and the streams combined after the readout (output columns over all
    tiles). ``reference_columns``: Scheme B reference columns, one per tile;
    they are not counted as readouts (whether they need their own readout is
    an open circuit question: the subtraction can be done in the current
    domain before the readout).
    """

    input_encoders: int
    row_drivers: int
    readouts: int
    readouts_per_tile: int
    reference_columns: int


def io_counts(mapping: ModelMapping, model: ModelSpec) -> IoCounts:
    """Input encoders, row drivers and readouts of ``mapping`` (the mapping of ``model``)."""
    first = model.layers[0]
    encoders = first.n_in if first.n_in is not None else first.channels * first.rows_per_channel
    rows = outputs = columns = references = 0
    for layer in mapping.layers:
        for tile in layer.tile_usage:
            rows += tile.rows_used
            columns += tile.cols_used
            references += tile.ref_cols
            if layer.r is None or tile.row_block == 0:    # depthwise: every tile has its own outputs
                outputs += tile.cols_used
    return IoCounts(encoders, rows, outputs, columns, references)
