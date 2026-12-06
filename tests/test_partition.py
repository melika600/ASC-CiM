"""Tests for ascim.mapping.partition: the shared L1/L2 partition helper."""

from __future__ import annotations

import math

import pytest

from ascim.mapping.partition import depthwise_partition, partition
from ascim.utils.config import HardwareConfig, load_hardware


@pytest.fixture(scope="module")
def hw() -> HardwareConfig:
    return load_hardware()


def _sizes(blocks: tuple[tuple[int, int], ...]) -> list[int]:
    return [stop - start for start, stop in blocks]


def _covers(blocks: tuple[tuple[int, int], ...], n: int) -> bool:
    """Blocks are contiguous, non-empty and cover range(n) exactly once."""
    flat = [i for start, stop in blocks for i in range(start, stop)]
    return flat == list(range(n))


def test_scheme_b_blocks(hw: HardwareConfig) -> None:
    p = partition(490, 128, "B", hw)
    assert _sizes(p.row_blocks) == [128, 128, 128, 106]
    assert p.input_blocks == p.row_blocks
    assert p.col_blocks == ((0, 128),)
    assert (p.r, p.c, p.tiles) == (4, 1, 4)
    assert [p.rows_used(i) for i in range(p.r)] == [128, 128, 128, 106]
    assert p.cols_used(0) == 128


def test_scheme_a_blocks(hw: HardwareConfig) -> None:
    p = partition(490, 128, "A", hw)
    assert _sizes(p.input_blocks) == [64] * 7 + [42]
    assert _sizes(p.row_blocks) == [128] * 7 + [84]
    assert (p.r, p.c, p.tiles) == (8, 1, 8)


def test_column_split(hw: HardwareConfig) -> None:
    p = partition(128, 640, "A", hw)
    assert (p.r, p.c, p.tiles) == (2, 5, 10)
    assert _sizes(p.col_blocks) == [128] * 5
    p = partition(128, 130, "B", hw)
    assert (p.r, p.c) == (1, 2) and _sizes(p.col_blocks) == [128, 2]


@pytest.mark.parametrize("scheme", ["A", "B"])
@pytest.mark.parametrize("n_in", [1, 7, 8, 63, 64, 65, 100, 127, 128, 129, 191, 192, 193, 490, 640])
@pytest.mark.parametrize("n_out", [1, 12, 128, 129, 640])
def test_blocks_cover_everything_and_match_formula(
    hw: HardwareConfig, scheme: str, n_in: int, n_out: int
) -> None:
    p = partition(n_in, n_out, scheme, hw)
    k = hw.scheme(scheme).rows_per_input
    assert _covers(p.input_blocks, n_in)
    assert _covers(p.row_blocks, k * n_in)
    assert _covers(p.col_blocks, n_out)
    assert max(_sizes(p.row_blocks)) <= hw.tile.rows
    assert max(_sizes(p.col_blocks)) <= hw.tile.cols
    # docs/spec.md §2 formulas
    assert p.r == math.ceil(k * n_in / hw.tile.rows)
    assert p.c == math.ceil(n_out / hw.tile.cols)
    assert p.tiles == p.r * p.c


@pytest.mark.parametrize("n_in", [1, 2, 63, 64, 65, 127, 128, 129, 191, 193, 245, 490, 641])
def test_scheme_a_never_splits_a_pair(hw: HardwareConfig, n_in: int) -> None:
    """Rows 2i (W+) and 2i+1 (W-) of every input lie in the same row block.

    Covers odd N_in and the 64-input tile boundary (63, 64, 65, 127..129).
    """
    p = partition(n_in, 16, "A", hw)

    def block_of(row: int) -> int:
        (index,) = [b for b, (start, stop) in enumerate(p.row_blocks) if start <= row < stop]
        return index

    for i in range(n_in):
        assert block_of(2 * i) == block_of(2 * i + 1), f"pair of input {i} is split"
    # row blocks are cut at input boundaries and hold the inputs of input_blocks
    for (r0, r1), (i0, i1) in zip(p.row_blocks, p.input_blocks, strict=True):
        assert (r0, r1) == (2 * i0, 2 * i1)
        assert r0 % 2 == 0 and r1 % 2 == 0


def test_partition_accepts_scheme_object(hw: HardwareConfig) -> None:
    assert partition(100, 64, hw.scheme("A"), hw) == partition(100, 64, "A", hw)


def test_partition_rejects_bad_sizes(hw: HardwareConfig) -> None:
    with pytest.raises(ValueError):
        partition(0, 10, "A", hw)
    with pytest.raises(ValueError):
        partition(10, 0, "B", hw)


def test_depthwise(hw: HardwareConfig) -> None:
    a = depthwise_partition(64, 9, "A", hw)
    assert (a.channels_per_tile, a.tiles) == (7, 10)
    assert _sizes(a.channel_blocks) == [7] * 9 + [1]
    assert a.rows_used(0) == 7 * 18 and a.cols_used(0) == 7
    assert a.rows_used(9) == 18 and a.cols_used(9) == 1
    b = depthwise_partition(64, 9, "B", hw)
    assert (b.channels_per_tile, b.tiles) == (14, 5)
    assert _sizes(b.channel_blocks) == [14] * 4 + [8]
    assert b.rows_used(0) == 126 and b.rows_used(4) == 72
    assert _covers(a.channel_blocks, 64) and _covers(b.channel_blocks, 64)


def test_depthwise_limits(hw: HardwareConfig) -> None:
    # one row per channel: limited by the 128 columns, not the rows
    assert depthwise_partition(300, 1, "B", hw).channels_per_tile == hw.tile.cols
    with pytest.raises(ValueError, match="more than a tile"):
        depthwise_partition(4, 65, "A", hw)
    with pytest.raises(ValueError):
        depthwise_partition(0, 9, "A", hw)
