"""Oracle test: reproduce every expected tile count in configs/models.yaml."""

from __future__ import annotations

import pytest

from ascim.mapping.tiles import fit_report, map_layer, map_model
from ascim.utils.config import HardwareConfig, ModelSpec, load_hardware, load_models

HW: HardwareConfig = load_hardware()
MODELS: dict[str, ModelSpec] = load_models(HW)
SCHEMES = ("A", "B")

LAYER_CASES = [
    pytest.param(model.name, index, scheme, id=f"{model.name}-{layer.name}-{scheme}")
    for model in MODELS.values()
    for index, layer in enumerate(model.layers)
    for scheme in SCHEMES
]
MODEL_CASES = [
    pytest.param(name, scheme, id=f"{name}-{scheme}") for name in MODELS for scheme in SCHEMES
]

# Fits by tile count, (A, B). Budgets 24 and 32: docs/overview.md §1.
# Budget 16: from the expected_tiles totals in models.yaml.
EXPECTED_FITS: dict[str, dict[int, tuple[bool, bool]]] = {
    "ds_cnn":  {16: (False, False), 24: (False, False), 32: (False, True)},
    "kws_fc":  {16: (True, True),   24: (True, True),   32: (True, True)},
    "kws_tc":  {16: (True, True),   24: (True, True),   32: (True, True)},
    "ae_640":  {16: (False, False), 24: (False, True),  32: (False, True)},
    "ae_512":  {16: (False, True),  24: (False, True),  32: (True, True)},
    "ae_256":  {16: (False, True),  24: (True, True),   32: (True, True)},
    "ae_256s": {16: (True, True),   24: (True, True),   32: (True, True)},
}


def test_oracle_is_complete() -> None:
    assert set(MODELS) == set(EXPECTED_FITS)
    assert len(LAYER_CASES) == 2 * sum(len(m.layers) for m in MODELS.values()) == 106


@pytest.mark.parametrize(("model", "index", "scheme"), LAYER_CASES)
def test_layer_matches_oracle(model: str, index: int, scheme: str) -> None:
    layer = MODELS[model].layers[index]
    expected = layer.expected[scheme]
    got = map_layer(layer, scheme, HW)
    assert got.tiles == expected.tiles
    # every oracle field that is present must match
    for field in ("r", "c", "channels_per_tile"):
        want = getattr(expected, field)
        if want is not None:
            assert getattr(got, field) == want, field
    if layer.type != "depthwise":
        assert got.r is not None and got.c is not None and got.r * got.c == got.tiles
    assert len(got.tile_usage) == got.tiles


@pytest.mark.parametrize(("model", "scheme"), MODEL_CASES)
def test_model_total_matches_oracle(model: str, scheme: str) -> None:
    spec = MODELS[model]
    mapping = map_model(spec, scheme, HW)
    assert mapping.tiles == spec.expected_tiles[scheme]
    assert mapping.tiles == sum(layer.expected[scheme].tiles for layer in spec.layers)
    assert mapping.weights == spec.weights
    assert (mapping.role, mapping.role_reason) == (spec.role, spec.role_reason)


@pytest.mark.parametrize(("model", "scheme"), MODEL_CASES)
def test_per_tile_usage(model: str, scheme: str) -> None:
    """rows_used/cols_used per tile are within the tile and account for every weight."""
    k = HW.scheme(scheme).rows_per_input
    for layer in map_model(MODELS[model], scheme, HW).layers:
        for tile in layer.tile_usage:
            assert 1 <= tile.rows_used <= HW.tile.rows
            assert 1 <= tile.cols_used <= HW.tile.cols
            assert tile.cells_used <= tile.rows_used * tile.cols_used
        assert sum(t.cells_used for t in layer.tile_usage) == k * layer.weights
        assert 0.0 < layer.utilization <= 1.0


@pytest.mark.parametrize(("model", "scheme"), MODEL_CASES)
def test_reference_and_spare_columns(model: str, scheme: str) -> None:
    """ref_cols is 1 (B) or 0 (A) on every tile; it never uses a redundancy spare."""
    want_ref = {"A": 0, "B": 1}[scheme]
    mapping = map_model(MODELS[model], scheme, HW)
    assert mapping.physical_rows == 136
    assert mapping.physical_cols == {"A": 136, "B": 137}[scheme]
    for layer in mapping.layers:
        for tile in layer.tile_usage:
            assert tile.ref_cols == want_ref
            assert tile.spare_cols_left >= 0
            assert tile.spare_cols_left == 0
            assert tile.active_cols == tile.cols_used + want_ref
            assert tile.active_cols + HW.tile.redundancy_cols <= mapping.physical_cols


def test_usage_examples() -> None:
    fc1_b = map_layer(MODELS["kws_fc"].layers[0], "B", HW)
    assert [(t.row_block, t.col_block, t.rows_used, t.cols_used) for t in fc1_b.tile_usage] == [
        (0, 0, 128, 128), (1, 0, 128, 128), (2, 0, 128, 128), (3, 0, 106, 128)]
    fc3_a = map_layer(MODELS["kws_fc"].layers[2], "A", HW)
    assert [(t.rows_used, t.cols_used) for t in fc3_a.tile_usage] == [(128, 12), (128, 12)]
    assert fc3_a.utilization == pytest.approx(12 / 128)
    dd1_a = map_layer(MODELS["ae_640"].layers[5], "A", HW)  # 8 -> 128
    assert [(t.rows_used, t.cols_used) for t in dd1_a.tile_usage] == [(16, 128)]
    out_b = map_layer(MODELS["ae_640"].layers[-1], "B", HW)  # 128 -> 640, 1x5
    assert [(t.row_block, t.col_block) for t in out_b.tile_usage] == [(0, j) for j in range(5)]
    dw_a = map_layer(MODELS["ds_cnn"].layers[1], "A", HW)
    assert (dw_a.r, dw_a.c, dw_a.channels_per_tile) == (None, None, 7)
    assert (dw_a.tile_usage[0].rows_used, dw_a.tile_usage[0].cols_used) == (126, 7)
    assert dw_a.tile_usage[0].cells_used == 126  # block-diagonal, not 126 × 7


@pytest.mark.parametrize(("model", "scheme"), MODEL_CASES)
def test_fit_report(model: str, scheme: str) -> None:
    assert HW.fabric.budgets == (32, 24, 16)
    report = fit_report(map_model(MODELS[model], scheme, HW), HW)
    assert report.tiles == MODELS[model].expected_tiles[scheme]
    assert [e.budget for e in report.entries] == [32, 24, 16]
    for budget, by_scheme in EXPECTED_FITS[model].items():
        assert report.fits(budget) == by_scheme[SCHEMES.index(scheme)], budget
    assert all(e.tiles == report.tiles for e in report.entries)


def test_fit_report_does_not_raise_and_describes() -> None:
    ds = fit_report(map_model(MODELS["ds_cnn"], "B", HW), HW)
    assert ds.describe() == (
        "26 tiles, fits 32 by count, does not fit 24, 16, "
        "reference only (needs inter-layer buffering), physical tile 136×137, "
        "bias: column offset current (assumption)"
    )
    assert (ds.physical_rows, ds.physical_cols) == (136, 137)
    ds_a = fit_report(map_model(MODELS["ds_cnn"], "A", HW), HW)
    assert ds_a.describe().startswith("46 tiles, does not fit 32, 24, 16, reference only")
    fc = fit_report(map_model(MODELS["kws_fc"], "A", HW), HW)
    assert fc.describe().startswith(
        "12 tiles, fits 32, 24, 16 by count, candidate, physical tile 136×136, bias: column offset current (assumption)")
    with pytest.raises(KeyError):
        fc.fits(48)
