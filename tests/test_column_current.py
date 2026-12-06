"""Column-current check: worst case from the mapping, typical from a trained model."""

from __future__ import annotations

import dataclasses
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from ascim.cost.column_current import (
    current_limit_uA,
    missing_inputs,
    row_duty,
    typical_currents,
    worst_case_currents,
)
from ascim.hw.effects import HwEffects
from ascim.hw.model import build_hw_mlp
from ascim.mapping.tiles import map_model
from ascim.models.mlp import build_mlp
from ascim.utils.config import CircuitConfig, ConfigError, load_hardware, load_models
from ascim.utils.provenance import REPO_ROOT

HW = load_hardware()
MODELS = load_models(HW)
# test values only (never written to configs/): 0.2 V, 2000 µA limit, no mirror
SET = dataclasses.replace(HW, circuit=CircuitConfig(0.2, 2000.0, 1.0, "bipolar"))
INPUT_CLIP = {"global": 4.0, "per_coefficient": [4.0] * 10}


def test_config_values_and_todo() -> None:
    assert (HW.device.g_lrs_uS, HW.device.g_hrs_uS) == (160.0, 13.8)
    assert HW.device.g_lrs_uS / HW.device.g_hrs_uS == pytest.approx(HW.device.g_on_off_ratio,
                                                                    rel=0.01)
    assert HW.circuit == CircuitConfig(None, None, None, None)     # all TODO: nothing invented
    assert missing_inputs(HW) == ["circuit.v_read", "circuit.modulator_i_max",
                                  "circuit.current_scale"]
    assert missing_inputs(HW, typical=True)[-1] == "circuit.stream_encoding"
    assert current_limit_uA(HW) is None and missing_inputs(SET, typical=True) == []
    assert current_limit_uA(dataclasses.replace(SET, circuit=CircuitConfig(0.2, 100.0, 0.5))) == 200.0


@pytest.mark.parametrize(("change", "message"), [
    (lambda r: r["device"].update(g_hrs_uS=15.0), "differs from g_on_off_ratio"),
    (lambda r: r["device"].update(g_lrs_uS=-1), "positive number or TODO"),
    (lambda r: r["circuit"].update(stream_encoding="ternary"), "stream_encoding"),
    (lambda r: r["circuit"].update(v_read="soon"), "positive number or TODO"),
    (lambda r: r["circuit"].pop("current_scale"), "missing key"),
    (lambda r: r["utilization"].update(half_min=0.95), "half_min exceeds full_min"),
    (lambda r: r["tile"].update(sizes=[64, 256]), "must contain the square project tile"),
    (lambda r: r["fabric"].update(grids=[[2, 2, 2]]), "pairs"),
])
def test_invalid_hardware_entries(tmp_path: Path, change, message: str) -> None:  # noqa: ANN001
    raw = yaml.safe_load((REPO_ROOT / "configs" / "hardware.yaml").read_text())
    change(raw)
    path = tmp_path / "hardware.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=message):
        load_hardware(path)


def test_values_can_be_set_and_the_ratio_tolerance_is_one_percent(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "hardware.yaml").read_text())
    raw["circuit"] = {"v_read": 0.2, "modulator_i_max": 50, "current_scale": 1,
                      "stream_encoding": "unipolar"}
    raw["device"]["g_hrs_uS"] = 160 / 11.6 * 1.009                # 0.9 % off: accepted
    path = tmp_path / "hardware.yaml"
    path.write_text(yaml.safe_dump(raw))
    hw = load_hardware(path)
    assert hw.circuit == CircuitConfig(0.2, 50.0, 1.0, "unipolar")


def test_worst_case_is_not_evaluated_without_the_circuit_values() -> None:
    result = worst_case_currents(map_model(MODELS["kws_fc"], "A", HW), HW)
    assert result.missing == ("circuit.v_read", "circuit.modulator_i_max", "circuit.current_scale")
    assert result.max_combined_uA is None and result.max_tile_column_uA is None
    assert result.flagged is None and result.total_i_uA is None and result.limit_uA is None
    assert all(t.i_column_uA is None and t.exceeds_limit is None for t in result.tiles)
    # the conductance sums need only the device values, which are given: 490 pairs, one G_max each
    assert result.max_combined_g_uS == 490 * 160.0
    assert result.max_combined_both_rows_g_uS == 980 * 160.0      # labelled upper bound only
    no_device = dataclasses.replace(HW, device=dataclasses.replace(HW.device, g_lrs_uS=None))
    assert worst_case_currents(map_model(MODELS["kws_fc"], "A", no_device),
                               no_device).max_combined_g_uS is None


def test_worst_case_per_tile_and_combined() -> None:
    a = worst_case_currents(map_model(MODELS["kws_fc"], "A", SET), SET)
    b = worst_case_currents(map_model(MODELS["kws_fc"], "B", SET), SET)
    assert a.missing == () and a.limit_uA == 2000.0
    # FC1 Scheme A: 980 rows in 8 row tiles (7 × 128 + 84) = 64 … 42 pairs per tile column.
    # A pair conducts one cell at a time (complementary streams): inputs × G_max × V_read.
    fc1 = [t for t in a.tiles if t.layer == "FC1"]
    assert [t.rows_per_column for t in fc1] == [128] * 7 + [84]
    assert [t.inputs_per_column for t in fc1] == [64] * 7 + [42]
    assert fc1[0].i_column_uA == pytest.approx(64 * 160.0 * 0.2)
    assert fc1[0].g_both_rows_uS == 128 * 160.0                    # upper bound, both rows on
    assert fc1[0].g_reference_uS == 0.0 and fc1[0].exceeds_limit is True       # 2048 > 2000 µA
    assert fc1[-1].exceeds_limit is False                          # 42 pairs: 1344 µA
    # combined after M8/KCL: all 490 inputs on one output column — the binding value
    combined = {c.layer: c for c in a.combined}
    assert (combined["FC1"].row_tiles, combined["FC1"].rows_per_column,
            combined["FC1"].inputs_per_column) == (8, 980, 490)
    assert combined["FC1"].i_uA == pytest.approx(490 * 160.0 * 0.2) == a.max_combined_uA
    assert a.max_tile_column_uA == pytest.approx(64 * 160.0 * 0.2)
    assert a.flagged == len(a.combined) == 3                       # 128 inputs: 4096 µA
    # Scheme B: half the rows; the reference column carries rows × (G_min + G_max)/2 × V_read
    b1 = [t for t in b.tiles if t.layer == "FC1"]
    assert [t.rows_per_column for t in b1] == [128, 128, 128, 106]
    assert [t.inputs_per_column for t in b1] == [128, 128, 128, 106]
    assert b1[0].i_reference_uA == pytest.approx(128 * 0.5 * (160.0 + 13.8) * 0.2)
    assert b.max_combined_uA == pytest.approx(490 * 160.0 * 0.2) == a.max_combined_uA   # A = B per input
    assert b.max_combined_both_rows_g_uS == b.max_combined_g_uS    # one row per input in B
    # totals over all active columns: equal weight columns, B adds its reference columns
    total_a = 160.0 * (490 * 128 + 128 * 128 + 128 * 12)
    total_b = total_a + 0.5 * 173.8 * (490 + 128 + 128)
    assert a.total_g_uS == pytest.approx(total_a) and b.total_g_uS == pytest.approx(total_b)
    assert a.total_g_uS / b.total_g_uS == pytest.approx(0.9951, abs=1e-4)
    assert a.total_i_uA == pytest.approx(0.2 * total_a)
    roomy = dataclasses.replace(SET, circuit=dataclasses.replace(SET.circuit, modulator_i_max=1e6))
    assert worst_case_currents(map_model(MODELS["kws_fc"], "A", roomy), roomy).flagged == 0
    # the combined current does not depend on the tile size; the per-tile one does
    small = worst_case_currents(map_model(MODELS["kws_fc"], "A", SET.with_tile_size(64)),
                                SET.with_tile_size(64))
    assert small.max_combined_uA == a.max_combined_uA
    assert small.max_tile_column_uA == pytest.approx(32 * 160.0 * 0.2)
    # depthwise tiles are block-diagonal: a column sees only its own 9 kernel inputs (18 rows in A)
    for scheme, rows in (("A", 18), ("B", 9)):
        dw = worst_case_currents(map_model(MODELS["ds_cnn"], scheme, SET), SET)
        assert min(t.rows_per_column for t in dw.tiles) == rows
        assert min(t.inputs_per_column for t in dw.tiles) == 9


def test_row_duty_rules() -> None:
    u = torch.tensor([-1.0, 0.0, 0.5, 1.0])
    assert row_duty(u, "bipolar", True).tolist() == [0.0, 0.5, 0.75, 1.0]
    assert row_duty(u, "bipolar", False).tolist() == [0.0, 0.5, 0.75, 1.0]     # also after the ReLU
    assert row_duty(u, "unipolar", True).tolist() == [0.0, 0.5, 0.75, 1.0]     # input: (1 + u)/2
    assert row_duty(u[1:], "unipolar", False).tolist() == [0.0, 0.5, 1.0]      # after the ReLU: u
    with pytest.raises(ValueError, match="stream encoding"):
        row_duty(u, "ternary", True)


def _model(scheme: str, hw=SET):  # noqa: ANN001, ANN202
    torch.manual_seed(0)
    core = build_mlp(MODELS["kws_fc"])
    model = build_hw_mlp(MODELS["kws_fc"], hw, scheme, HwEffects.from_defaults(hw),
                         state=core.state_dict(), clip_init=[3.0, 3.0, 3.0], input_clip=INPUT_CLIP)
    return model.eval()


@pytest.mark.parametrize("encoding", ["bipolar", "unipolar"])
@pytest.mark.parametrize("scheme", ["A", "B"])
def test_typical_currents_from_cells_and_duty(scheme: str, encoding: str) -> None:
    hw = dataclasses.replace(SET, circuit=dataclasses.replace(SET.circuit, stream_encoding=encoding))
    model = _model(scheme, hw)
    x = torch.randn(200, 490) * 2
    result = typical_currents(model, x, hw, "kws_fc")
    assert result.kind == "typical" and result.missing == ()
    assert len(result.tiles) == sum(l.partition.tiles for l in model.layers)
    # recompute layer 2 by hand: duty of its input streams, cells → conductances
    with torch.no_grad():
        h = torch.relu(model.layers[0](model.input_quant(x)))
        u = h / model.layers[0].out_quant.clip
        duty = (0.5 * (1 + u) if encoding == "bipolar" else u).mean(0).double()
        layer, span = model.layers[1], 160.0 - 13.8
        cells = {k: v.double() for k, v in layer.cells().items()}
        if scheme == "A":
            g = ((13.8 + cells["plus"] / float(layer.w_absmax) * span) * duty
                 + (13.8 + cells["minus"] / float(layer.w_absmax) * span) * (1 - duty))
        else:
            g = (13.8 + cells["main"] * span) * duty
    expected = float(g.sum(dim=1).max()) * 0.2
    combined = [c for c in result.combined if c.layer == "L2"]
    assert len(combined) == 1 and combined[0].i_uA == pytest.approx(expected, rel=1e-9)
    worst = worst_case_currents(map_model(MODELS["kws_fc"], scheme, hw), hw)
    assert result.max_combined_uA < worst.max_combined_uA          # below the all-inputs-on bound
    assert 0 < result.total_g_uS < worst.total_g_uS
    if scheme == "B":                                              # reference column: Σ d_i · G_mid
        tile = next(t for t in result.tiles if t.layer == "L2")
        assert tile.g_reference_uS == pytest.approx(float(duty.sum()) * 0.5 * 173.8, rel=1e-9)
    else:
        assert all(t.g_reference_uS == 0.0 for t in result.tiles)
    # row tiles of the split first layer add up to more than any single tile
    first = [t for t in result.tiles if t.layer == "L1"]
    first_combined = next(c for c in result.combined if c.layer == "L1")
    assert first_combined.row_tiles == len(first) > 1
    assert first_combined.g_uS > max(t.g_column_uS for t in first)
    assert first_combined.g_uS <= sum(t.g_column_uS for t in first) + 1e-6


def test_scheme_a_pair_conducts_with_d_and_one_minus_d() -> None:
    """A zero weight pair (both cells at G_min) carries G_min whatever the duty: d + (1 − d) = 1."""
    model = _model("A")
    with torch.no_grad():
        for layer in model.layers:
            layer.weight.zero_()
            layer.weight[0, 0] = 1.0                               # keeps the weight scale defined
            layer.refresh_w_absmax()
    result = typical_currents(model, torch.randn(50, 490), SET, "kws_fc")
    last = [c for c in result.combined if c.layer == "L3"][0]
    # every column except column 0: 128 pairs at G_min
    assert min(t.g_column_uS for t in result.tiles if t.layer == "L3") <= last.g_uS
    tiles = [t for t in result.tiles if t.layer == "L2"]
    assert tiles[0].g_column_uS >= 64 * 13.8 - 1e-9


def test_typical_is_not_evaluated_without_the_encoding() -> None:
    model = _model("A", HW)
    result = typical_currents(model, torch.randn(10, 490), HW, "kws_fc")
    assert result.tiles == () and result.max_combined_uA is None and result.total_g_uS is None
    assert "circuit.stream_encoding" in result.missing
    with_encoding = typical_currents(model, torch.randn(10, 490), HW, "kws_fc", encoding="bipolar")
    assert with_encoding.max_combined_g_uS > 0 and with_encoding.max_combined_uA is None   # no v_read
    off = build_hw_mlp(MODELS["kws_fc"], SET, "A", HwEffects(), clip_init=[3.0] * 3)
    with pytest.raises(ValueError, match="b_in and b_out"):
        typical_currents(off, torch.randn(4, 490), SET, "kws_fc")


def test_tile_study_script(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "tile_study.py"), "--runs-root",
         str(tmp_path / "runs"), "--out", str(tmp_path / "report")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-1500:]
    text = (tmp_path / "report" / "tile_study.md").read_text()
    (run,) = (tmp_path / "runs").glob("*_tile_study_*")
    assert (run / "summary_tile_study.md").read_text() == text
    for heading in ("## Tiles per model", "## Tile utilization", "## Fabric fit",
                    "## Configurable tile", "## Column current"):
        assert heading in text
    assert "| kws_fc | 44 | 22 | 12 | 6 | 6 | 4 |" in text
    assert "| 128 | 136×137 |" in text and "| 64 | 68×69 |" in text
    assert "do not depend on the tile size" in text
    assert "the binding value" in text
    assert "| kws_fc + ae_512 | B | 128 | 22 | no | no | yes | yes |" in text
    # nothing invented: the currents need the TODO values
    assert "Missing for the worst case: circuit.v_read, circuit.modulator_i_max, circuit.current_scale" in text
    row = next(l for l in text.splitlines() if l.startswith("| kws_fc | A | 128 | 64 |"))
    # physical bound 490 × 160 µS (binding), both-rows-on upper bound 980 × 160 µS; µA not evaluated
    assert "| 10240 | 490 | 78400 | 156800 | not evaluated | not evaluated | not evaluated |" in row
    assert "does not depend on the tile size; only the per-tile value does" in text
    assert "| kws_fc | 128 | 12902400 | 12967227 | 1.00 | not evaluated |" in text
    assert "Input encoders" in text and "Row drivers" in text and "Reference columns" in text
    assert "Alternative: readout per tile, streams combined after readout" in text
    assert "Readout assumptions: with the M8/KCL combiner" in text
    assert "| kws_fc | A | 128 | 12 | no | yes | yes | yes | 490 | 1492 | 268 | 1304 | 0 |" in text
    assert "| kws_tc | B | 128 | 4 | yes | yes | yes | yes | 100 | 292 | 204 | 204 | 4 |" in text
