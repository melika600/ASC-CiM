"""Tile partition of one layer: the single helper shared by L1 and L2.

The L2 mapper (tile counts, routing) and the L1 crossbar layers (per-tile
reference columns) must both call the functions here, so they cannot
disagree about which rows and columns sit in which tile (docs/spec.md §2).

Row layout. Every input owns ``rows_per_input`` adjacent crossbar rows:

- Scheme A (differential): rows ``2i`` and ``2i+1`` hold W+ and W- of input
  ``i``. The subtraction happens by KCL on the shared column, so both cells of
  a pair must be in the same tile. Row blocks are therefore cut at input
  boundaries: a tile holds ``tile.rows // 2`` inputs.
- Scheme B (offset + reference): row ``i`` holds W' of input ``i``.

All blocks are half-open index ranges ``(start, stop)``.
"""

from __future__ import annotations

from dataclasses import dataclass

from ascim.utils.config import HardwareConfig, SchemeConfig

Block = tuple[int, int]


def _blocks(n: int, size: int) -> tuple[Block, ...]:
    """Cut ``range(n)`` into consecutive blocks of at most ``size``."""
    return tuple((start, min(start + size, n)) for start in range(0, n, size))


def _scheme(scheme: SchemeConfig | str, hw: HardwareConfig) -> SchemeConfig:
    return hw.scheme(scheme) if isinstance(scheme, str) else scheme


@dataclass(frozen=True)
class TilePartition:
    """Partition of an ``n_in × n_out`` layer into ``r × c`` tiles.

    Tile ``(i, j)`` holds the inputs ``input_blocks[i]`` (crossbar rows
    ``row_blocks[i]``) and the outputs ``col_blocks[j]``.
    """

    scheme: str
    n_in: int
    n_out: int
    rows_per_input: int
    input_blocks: tuple[Block, ...]
    row_blocks: tuple[Block, ...]
    col_blocks: tuple[Block, ...]

    @property
    def r(self) -> int:
        """Number of row tiles (r > 1: row split, partial sums combined)."""
        return len(self.row_blocks)

    @property
    def c(self) -> int:
        """Number of column tiles (c > 1: column split, inputs fan out)."""
        return len(self.col_blocks)

    @property
    def tiles(self) -> int:
        """Total number of tiles, r × c."""
        return self.r * self.c

    def rows_used(self, row_block: int) -> int:
        """Active crossbar rows in every tile of this row block."""
        start, stop = self.row_blocks[row_block]
        return stop - start

    def cols_used(self, col_block: int) -> int:
        """Active weight columns in every tile of this column block.

        The Scheme B reference column is a spare physical column and is not
        counted here.
        """
        start, stop = self.col_blocks[col_block]
        return stop - start


def partition(
    n_in: int, n_out: int, scheme: SchemeConfig | str, hw: HardwareConfig
) -> TilePartition:
    """Partition a layer with ``n_in`` inputs and ``n_out`` outputs into tiles.

    Scheme A: tiles = ceil(2·n_in / rows) × ceil(n_out / cols).
    Scheme B: tiles = ceil(n_in / rows) × ceil(n_out / cols).
    The rows of one input are never split across tiles.
    """
    if n_in < 1 or n_out < 1:
        raise ValueError(f"n_in and n_out must be >= 1, got {n_in} and {n_out}")
    scheme = _scheme(scheme, hw)
    k = scheme.rows_per_input
    if hw.tile.rows % k:
        raise ValueError(
            f"tile rows ({hw.tile.rows}) must be a multiple of rows_per_input ({k})"
        )
    input_blocks = _blocks(n_in, hw.tile.rows // k)
    return TilePartition(
        scheme=scheme.key,
        n_in=n_in,
        n_out=n_out,
        rows_per_input=k,
        input_blocks=input_blocks,
        row_blocks=tuple((a * k, b * k) for a, b in input_blocks),
        col_blocks=_blocks(n_out, hw.tile.cols),
    )


@dataclass(frozen=True)
class DepthwisePartition:
    """Partition of a depthwise layer (DS-CNN reference, tile counts only).

    Each channel is a separate ``rows_per_channel × 1`` kernel: it owns
    ``rows_per_channel · rows_per_input`` rows and one column of a tile
    (block-diagonal). Tile ``i`` holds the channels ``channel_blocks[i]``.
    """

    scheme: str
    channels: int
    rows_per_channel: int
    rows_per_input: int
    channels_per_tile: int
    channel_blocks: tuple[Block, ...]

    @property
    def tiles(self) -> int:
        """Total number of tiles."""
        return len(self.channel_blocks)

    def cols_used(self, tile: int) -> int:
        """Active columns of this tile (one per channel)."""
        start, stop = self.channel_blocks[tile]
        return stop - start

    def rows_used(self, tile: int) -> int:
        """Active crossbar rows of this tile."""
        return self.cols_used(tile) * self.rows_per_channel * self.rows_per_input


def depthwise_partition(
    channels: int, rows_per_channel: int, scheme: SchemeConfig | str, hw: HardwareConfig
) -> DepthwisePartition:
    """Partition a depthwise layer.

    channels per tile = floor(rows / (rows_per_channel · rows_per_input)),
    limited by the number of columns; tiles = ceil(channels / channels per tile).
    """
    if channels < 1 or rows_per_channel < 1:
        raise ValueError(
            f"channels and rows_per_channel must be >= 1, got {channels} and {rows_per_channel}"
        )
    scheme = _scheme(scheme, hw)
    rows_per_kernel = rows_per_channel * scheme.rows_per_input
    channels_per_tile = min(hw.tile.rows // rows_per_kernel, hw.tile.cols)
    if channels_per_tile < 1:
        raise ValueError(
            f"one depthwise kernel needs {rows_per_kernel} rows under scheme "
            f"{scheme.key}, more than a tile ({hw.tile.rows} rows)"
        )
    return DepthwisePartition(
        scheme=scheme.key,
        channels=channels,
        rows_per_channel=rows_per_channel,
        rows_per_input=scheme.rows_per_input,
        channels_per_tile=channels_per_tile,
        channel_blocks=_blocks(channels, channels_per_tile),
    )
