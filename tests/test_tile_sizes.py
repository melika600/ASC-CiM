"""Tile size as a parameter, utilization classes, fabric fit and superset tile."""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ascim.mapping.fabric import candidate_pairs, fabric_budgets, fabric_entries, superset_tile
from ascim.mapping.tiles import map_model
from ascim.mapping.utilization import io_counts, utilization_summary
from ascim.utils.config import ConfigError, load_hardware, load_models
from ascim.utils.provenance import REPO_ROOT

HW = load_hardware()
MODELS = load_models(HW)
ROWS_PER_INPUT = {"A": 2, "B": 1}


def closed_form_tiles(layer, scheme: str, size: int) -> int:  # noqa: ANN001
    """Tile count of one layer, written independently of ascim.mapping.

    Dense / im2col: ceil(k·n_in / size) × ceil(n_out / size), k = 2 (A) or 1 (B).
    Depthwise: ceil(channels / floor(size / (k · rows_per_channel))).
    """
    k = ROWS_PER_INPUT[scheme]
    if layer.type == "depthwise":
        per_tile = min(size // (k * layer.rows_per_channel), size)
        return math.ceil(layer.channels / per_tile)
    return math.ceil(k * layer.n_in / size) * math.ceil(layer.n_out / size)


def test_tile_sizes_in_the_config() -> None:
    assert HW.tile.sizes == (64, 128, 256) and (HW.tile.rows, HW.tile.cols) == (128, 128)
    for size, physical in ((64, (68, 68, 69)), (128, (136, 136, 137)), (256, (272, 272, 273))):
        hw = HW.with_tile_size(size)
        assert (hw.tile.rows, hw.tile.cols) == (size, size)
        assert hw.tile.redundancy_rows == hw.tile.redundancy_cols == size // 16
        assert (hw.tile.physical_rows, hw.physical_cols("A"), hw.physical_cols("B")) == physical
        assert superset_tile(hw) == (physical[0], physical[2])    # runs either scheme
    assert HW.with_tile_size(128) == HW
    for bad in (0, 100, 8):
        with pytest.raises(ConfigError, match="multiple of 16"):
            HW.with_tile_size(bad)


@pytest.mark.parametrize("size", [64, 128, 256])
@pytest.mark.parametrize("scheme", ["A", "B"])
def test_mapper_equals_the_closed_form_counts(size: int, scheme: str) -> None:
    hw = HW.with_tile_size(size)
    for name, model in MODELS.items():
        mapping = map_model(model, scheme, hw)
        for layer, mapped in zip(model.layers, mapping.layers, strict=True):
            assert mapped.tiles == closed_form_tiles(layer, scheme, size), (name, layer.name)
        if size == 128:                                           # models.yaml: the oracle for 128 only
            assert mapping.tiles == model.expected_tiles[scheme]


def test_known_counts_at_64_and_256() -> None:
    """Hand-computed: KWS-FC 490→128→128→12 and the DS-CNN depthwise rule."""
    counts = {(s, n): map_model(MODELS["kws_fc"], s, HW.with_tile_size(n)).tiles
              for s in "AB" for n in (64, 256)}
    # A @ 64: ceil(980/64)·2 + ceil(256/64)·2 + ceil(256/64)·1 = 32 + 8 + 4
    assert counts == {("A", 64): 44, ("B", 64): 22, ("A", 256): 6, ("B", 256): 4}
    dw = next(l for l in MODELS["ds_cnn"].layers if l.type == "depthwise")
    per_tile = {(s, n): map_model(MODELS["ds_cnn"], s, HW.with_tile_size(n)).layers[
        MODELS["ds_cnn"].layers.index(dw)].channels_per_tile for s in "AB" for n in (64, 256)}
    assert per_tile == {("A", 64): 3, ("B", 64): 7, ("A", 256): 14, ("B", 256): 28}


def test_utilization_classes() -> None:
    u = HW.utilization
    assert (u.full_min, u.half_min) == (0.90, 0.50)
    assert [u.classify(f) for f in (1.0, 0.90, 0.899, 0.50, 0.499, 0.0)] == [
        "full", "full", "half", "half", "sparse", "sparse"]
    # KWS-FC, Scheme A, 128: FC1 = 8 row tiles (7 full of 128 rows, one of 84 rows = 65.6 %),
    # FC2 = 2 full tiles, FC3 = 2 tiles of 128 × 12 (9.4 %)
    s = utilization_summary(map_model(MODELS["kws_fc"], "A", HW), HW)
    assert (s.tiles, s.full, s.half, s.sparse) == (12, 9, 1, 2)
    assert s.weight_cells == 2 * 80640
    assert s.logical_utilization == pytest.approx(2 * 80640 / (12 * 128 * 128))
    assert s.physical_utilization == pytest.approx(2 * 80640 / (12 * 136 * 136))
    b = utilization_summary(map_model(MODELS["kws_fc"], "B", HW), HW)
    assert (b.tiles, b.full, b.half, b.sparse) == (6, 4, 1, 1)
    assert b.physical_utilization == pytest.approx(80640 / (6 * 136 * 137))
    big = utilization_summary(map_model(MODELS["kws_tc"], "B", HW.with_tile_size(256)),
                              HW.with_tile_size(256))
    assert (big.tile_size, big.tiles, big.sparse) == (256, 4, 4)


def test_rows_driven_and_readouts() -> None:
    fc = MODELS["kws_fc"]
    # input encoders: the 490 model inputs only. Row drivers: 490 + 128 + 128 = 746 inputs
    # (×2 rows in A); FC1 at 128 has c = 1, so no fan-out. Readouts: one per output column
    # after the M8/KCL combiner = 128 + 128 + 12. Alternative (per tile): FC1 8 row tiles ×
    # 128, FC2 2 × 128, FC3 2 × 12 in A. Reference columns are not readouts.
    a, b = (io_counts(map_model(fc, s, HW), fc) for s in "AB")
    assert (a.input_encoders, a.row_drivers, a.readouts, a.readouts_per_tile,
            a.reference_columns) == (490, 1492, 268, 8 * 128 + 2 * 128 + 2 * 12, 0)
    assert (b.input_encoders, b.row_drivers, b.readouts, b.readouts_per_tile,
            b.reference_columns) == (490, 746, 268, 4 * 128 + 128 + 12, 6)
    # at 64 every 128-wide layer is column-split: the rows of both column tiles are driven
    small = io_counts(map_model(fc, "B", HW.with_tile_size(64)), fc)
    assert (small.input_encoders, small.row_drivers, small.reference_columns) == (
        490, 2 * 490 + 2 * 128 + 128, 22)
    assert small.readouts_per_tile == 8 * 128 + 2 * 128 + 2 * 12
    tc = MODELS["kws_tc"]
    assert io_counts(map_model(tc, "A", HW), tc).input_encoders == 100
    # Σ n_out: the same for both schemes and every tile size
    for model, expected in ((fc, 268), (tc, 204)):
        assert {io_counts(map_model(model, s, HW.with_tile_size(n)), model).readouts
                for s in "AB" for n in HW.tile.sizes} == {expected}


def test_fabric_fit_alone_and_pairs() -> None:
    assert fabric_budgets(HW) == {4: "4 (2×2)", 16: "16 (4×4)", 24: "24", 32: "32"}
    assert candidate_pairs(MODELS) == [
        (k, a) for k in ("kws_fc", "kws_tc") for a in ("ae_512", "ae_256", "ae_256s")]
    entries = {e.label: e for e in fabric_entries(MODELS, "B", HW)}
    assert set(entries) == set(MODELS) | {f"{k} + {a}" for k, a in candidate_pairs(MODELS)}
    assert entries["kws_tc"].fits == {4: True, 16: True, 24: True, 32: True}
    assert entries["kws_fc"].fits == {4: False, 16: True, 24: True, 32: True}
    pair = entries["kws_fc + ae_512"]                              # docs/overview.md §1: 22 tiles in Scheme B
    assert pair.tiles == 6 + 16 == 22 and pair.fits == {4: False, 16: False, 24: True, 32: True}
    assert pair.logical_cells == 22 * 128 * 128
    assert pair.row_drivers == entries["kws_fc"].row_drivers + entries["ae_512"].row_drivers
    assert pair.input_encoders == 490 + 512
    assert pair.readouts == 268 + entries["ae_512"].readouts
    assert pair.readouts_per_tile == (entries["kws_fc"].readouts_per_tile
                                      + entries["ae_512"].readouts_per_tile)
    assert pair.reference_columns == 22
    a = {e.label: e for e in fabric_entries(MODELS, "A", HW)}
    assert a["kws_tc + ae_256"].tiles == 28 and a["kws_fc + ae_256s"].tiles == 27   # docs/overview.md §1
    assert a["ae_640"].fits[32] is False                           # reported, never raised
    big = {e.label: e for e in fabric_entries(MODELS, "B", HW.with_tile_size(256))}
    assert big["kws_fc"].tiles == 4 and big["kws_fc"].fits[4] and big["kws_fc"].tile_size == 256


def test_map_script_tile_option(tmp_path: Path) -> None:
    script = str(REPO_ROOT / "scripts" / "map.py")
    done = subprocess.run([sys.executable, script, "--model", "kws_fc", "--tile", "64",
                           "--runs-root", str(tmp_path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
    (run,) = tmp_path.glob("*_map_kws_fc_*")
    metrics = json.loads((run / "metrics.json").read_text())
    config = yaml.safe_load((run / "config.yaml").read_text())
    assert metrics["tile_size"] == config["tile_size"] == 64
    assert {s: metrics["fit"][s]["tiles"] for s in "AB"} == {"A": 44, "B": 22}
    assert metrics["superset_physical_tile"] == [68, 69]
    assert metrics["utilization"]["A"]["tiles"] == 44
    assert "Physical tile" in (run / "routing.md").read_text()
    bad = subprocess.run([sys.executable, script, "--model", "kws_fc", "--tile", "100",
                          "--runs-root", str(tmp_path)], capture_output=True, text=True)
    assert bad.returncode != 0 and "--tile must be one of" in bad.stderr


def test_models_yaml_is_still_checked_at_the_project_size() -> None:
    with pytest.raises(ConfigError, match="differs from hardware.yaml"):
        load_models(HW.with_tile_size(64))                         # the oracle is for 128 only
    assert dataclasses.replace(HW.with_tile_size(64), tile=HW.tile) == HW
