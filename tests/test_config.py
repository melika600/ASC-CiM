"""Tests for ascim.utils.config."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from ascim.utils.config import (
    HARDWARE_PATH,
    MODEL_ROLES_PATH,
    MODELS_PATH,
    ROLE_CANDIDATE,
    ROLE_REFERENCE_ONLY,
    ConfigError,
    load_hardware,
    load_model_roles,
    load_models,
)

Mutation = Callable[[dict[str, Any]], None]


def _mutated(src: Path, tmp_path: Path, mutate: Mutation) -> Path:
    data = copy.deepcopy(yaml.safe_load(src.read_text()))
    mutate(data)
    out = tmp_path / src.name
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    return out


def _set(path: str, value: Any) -> Mutation:
    """Mutation that sets ``a.b.c`` (list indices allowed) to ``value``."""
    def mutate(data: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        node: Any = data
        for key in parents:
            node = node[int(key)] if isinstance(node, list) else node[key]
        if isinstance(node, list):
            node[int(last)] = value
        else:
            node[last] = value
    return mutate


def _delete(path: str) -> Mutation:
    def mutate(data: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        node: Any = data
        for key in parents:
            node = node[int(key)] if isinstance(node, list) else node[key]
        del node[last]
    return mutate


# ------------------------------- real files -------------------------------- #
def test_load_hardware_real_file() -> None:
    hw = load_hardware()
    assert (hw.tile.rows, hw.tile.cols) == (128, 128)
    assert (hw.tile.redundancy_rows, hw.tile.redundancy_cols) == (8, 8)
    assert hw.tile.physical_rows == 136
    assert (hw.physical_cols("A"), hw.physical_cols("B")) == (136, 137)
    assert hw.fabric.budgets == (32, 24, 16)
    assert hw.scheme("A").rows_per_input == 2 and not hw.scheme("A").reference_column
    assert hw.scheme("B").rows_per_input == 1 and hw.scheme("B").offset_c == 0.5
    assert hw.scheme("A").layout == "interleaved" and hw.scheme("B").layout is None
    assert (hw.scheme("A").ref_cols, hw.scheme("B").ref_cols) == (0, 1)
    assert hw.bias_uses_crossbar_row is False
    assert hw.bias_applied_at == "column_offset_current"
    assert hw.bias_split_layers == "once_per_output"
    d = hw.hw_effects.defaults
    assert (d.b_out, d.sigma, d.b_w, d.b_in) == (8, 0.0, 3, 5)
    assert hw.hw_effects.sweep_values.b_out == (2, 3, 4, 5, 6, 8)
    assert hw.hw_effects.sweep_values.sigma == (0.0, 0.02, 0.05, 0.10, 0.20)
    assert hw.hw_effects.clip.ema_momentum == 0.99
    assert hw.hw_effects.eval_noise_instances == 5
    assert hw.hw_effects.clip.percentile == 99.9
    assert (hw.hw_effects.input_clip.mode, hw.hw_effects.input_clip.percentile) == ("global", 99.9)
    assert hw.hw_effects.noise.clamp == "nonnegative"
    assert hw.device.g_on_off_ratio == 11.6
    assert hw.device.g_min_fraction == pytest.approx(1 / 10.6)
    assert (hw.hw_effects.weight_range.mode, hw.hw_effects.b_w_levels_b) == ("mse", "odd")
    assert (hw.hw_effects.clip.mode, hw.hw_effects.clip.calibration_batches) == ("ema_mse", 20)
    assert (hw.hw_effects.mse_search.points, hw.hw_effects.mse_search.min_fraction) == (100, 0.05)
    assert hw.hw_effects.eval_noise_seeds() == (0, 1, 2, 3, 4)
    assert hw.seeds == (0, 1, 2)
    assert hw.accuracy_tolerance == 0.01
    with pytest.raises(ConfigError, match="unknown scheme"):
        hw.scheme("C")


def test_load_models_real_file() -> None:
    models = load_models(load_hardware())
    assert list(models) == ["kws_fc", "kws_tc", "ae_640", "ae_512", "ae_256", "ae_256s", "ds_cnn"]
    fc = models["kws_fc"]
    assert fc.weights == 80640 and fc.expected_tiles == {"A": 12, "B": 6}
    assert [(layer.n_in, layer.n_out, layer.act) for layer in fc.layers] == [
        (490, 128, "relu"), (128, 128, "relu"), (128, 12, "none")]
    assert fc.layers[0].expected["A"].r == 8 and fc.layers[0].expected["B"].tiles == 4
    assert fc.role == ROLE_CANDIDATE and fc.role_reason is None
    assert [layer.name for layer in models["ae_640"].layers] == [
        "D1", "E2", "E3", "E4", "Bottleneck", "Dd1", "Dd2", "Dd3", "Dd4", "Out"]
    ds = models["ds_cnn"]
    assert ds.role == ROLE_REFERENCE_ONLY and "buffering" in (ds.role_reason or "")
    dw = ds.layers[1]
    assert dw.type == "depthwise" and (dw.channels, dw.rows_per_channel) == (64, 9)
    assert dw.positions == 125 and dw.expected["A"].channels_per_tile == 7
    assert ds.layers[0].type == "conv_im2col" and ds.layers[-1].type == "dense"


def test_every_model_has_exactly_one_role() -> None:
    roles = load_model_roles()
    models = load_models(load_hardware())
    assert set(roles) == set(models)
    assert {n for n, (r, _) in roles.items() if r == ROLE_REFERENCE_ONLY} == {"ds_cnn", "ae_640"}


# ----------------------------- invalid hardware ---------------------------- #
@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_set("tile.rows", 0), r"tile\.rows"),
        (_set("tile.rows", "128"), r"tile\.rows"),
        (_set("tile.cols", 12.5), r"tile\.cols"),
        (_set("tile.rows", True), r"tile\.rows"),
        (_set("tile.physical_rows", 136), r"unknown key.*physical_rows"),
        (_set("tile.physical_cols", 136), r"unknown key.*physical_cols"),
        (_set("tile.rows", 127), r"redundancy_rows.*1 spare per 16"),
        (_set("tile.redundancy_rows", 7), r"redundancy_rows.*1 spare per 16"),
        (_set("tile.redundancy_cols", 9), r"redundancy_cols.*1 spare per 16"),
        (_delete("tile.redundancy_cols"), r"missing key.*redundancy_cols"),
        (_delete("tile.cols"), r"missing key.*cols"),
        (_set("tile.extra", 1), r"unknown key.*extra"),
        (_set("fabric.tile_budget", -1), "tile_budget"),
        (_set("fabric.tile_budget_alternatives", [24, 24]), "duplicate"),
        (_set("schemes.A.rows_per_input", 3), "rows_per_input"),
        (_delete("schemes.B"), r"missing key.*B"),
        (_delete("schemes.B.offset_c"), "offset_c"),
        (_set("schemes.B.offset_c", 1.5), "offset_c"),
        (_set("schemes.A.offset_c", 0.5), "offset_c"),
        (_set("schemes.B.reference_column", "yes"), "reference_column"),
        (_set("schemes.A.layout", "paired_arrays"), "reserved and not implemented"),
        (_set("schemes.A.layout", "stacked"), r"schemes\.A\.layout"),
        (_delete("schemes.A.layout"), r"schemes\.A\.layout"),
        (_set("schemes.B.layout", "interleaved"), r"schemes\.B\.layout"),
        (_set("bias.uses_crossbar_row", True), "uses_crossbar_row"),
        (_set("bias.applied_at", "crossbar_row"), r"bias\.applied_at"),
        (_set("bias.split_layers", "per_tile"), r"bias\.split_layers"),
        (_delete("bias.applied_at"), r"missing key.*applied_at"),
        (_set("hw_effects.defaults.b_out", 7), "not in sweep_values"),
        (_set("hw_effects.sweep_values.sigma", [0.0, -0.1]), "sigma"),
        (_set("hw_effects.sweep_values.b_w", [0, 3]), "b_w"),
        (_set("hw_effects.sweep_values.b_in", []), "b_in"),
        (_set("hw_effects.clip.ema_momentum", 1.0), "ema_momentum"),
        (_set("hw_effects.clip.percentile", 101.0), "percentile"),
        (_set("hw_effects.input_clip.mode", "per_frame"), "input_clip.mode"),
        (_set("hw_effects.noise.clamp", "none"), "noise.clamp"),
        (_set("device.g_on_off_ratio", 1.0), "g_on_off_ratio"),
        (_set("device.g_on_off_ratio", "high"), "g_on_off_ratio"),
        (_set("hw_effects.weight_range.mode", "rms"), "weight_range.mode"),
        (_set("hw_effects.b_w_levels_B", "even"), "b_w_levels_B"),
        (_set("hw_effects.clip.mode", "max"), "clip.mode"),
        (_set("hw_effects.mse_search.min_fraction", 0.0), "min_fraction"),
        (_set("hw_effects.mse_search.points", 1), "points"),
        (_set("hw_effects.eval_noise_instances", 0), "eval_noise_instances"),
        (_set("seeds", []), "seeds"),
        (_set("seeds", [0, 0]), "duplicate"),
        (_set("accuracy_tolerance", 2), "accuracy_tolerance"),
        (_set("unknown_section", {}), "unknown key"),
    ],
)
def test_invalid_hardware_raises(tmp_path: Path, mutate: Mutation, match: str) -> None:
    path = _mutated(HARDWARE_PATH, tmp_path, mutate)
    with pytest.raises(ConfigError, match=match) as err:
        load_hardware(path)
    assert "hardware.yaml" in str(err.value)


def test_missing_and_malformed_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_hardware(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("tile: [1, 2\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_hardware(bad)
    bad.write_text("- 1\n")
    with pytest.raises(ConfigError, match="mapping"):
        load_hardware(bad)


# ------------------------------ invalid models ----------------------------- #
@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_set("tile_rows", 64), r"tile_rows = 64 differs from hardware\.yaml \(128\)"),
        (_set("tile_cols", 256), r"tile_cols = 256 differs from hardware\.yaml \(128\)"),
        (_set("models.kws_fc.weights", 0), r"kws_fc\.weights"),
        (_set("models.kws_fc.layers.0.n_in", -5), r"kws_fc\.layers\[0\]\.n_in"),
        (_delete("models.kws_fc.layers.0.n_out"), r"missing key.*n_out"),
        (_set("models.kws_fc.layers.0.act", "tanh"), "act"),
        (_set("models.kws_fc.layers.0.type", "lstm"), "type"),
        (_set("models.kws_fc.layers.1.name", "FC1"), "duplicate layer names"),
        (_delete("models.kws_fc.layers.0.expected_B"), r"missing key.*expected_B"),
        (_delete("models.kws_fc.layers.0.expected_A.tiles"), r"missing key.*tiles"),
        (_set("models.kws_fc.layers.0.expected_A.rows", 8), r"unknown key.*rows"),
        (_set("models.kws_fc.expected_tiles", {"A": 12}), r"missing key.*B"),
        (_set("models.kws_fc.layers", []), "layers"),
        (_delete("models.ds_cnn.layers.1.rows_per_channel"), r"missing key.*rows_per_channel"),
        (_set("models.ds_cnn.layers.1.n_in", 9), r"unknown key.*n_in"),
        (_delete("models.ds_cnn.layers.0.positions"), r"missing key.*positions"),
        (_set("models", {}), "models"),
    ],
)
def test_invalid_models_raises(tmp_path: Path, mutate: Mutation, match: str) -> None:
    path = _mutated(MODELS_PATH, tmp_path, mutate)
    with pytest.raises(ConfigError, match=match) as err:
        load_models(load_hardware(), path)
    assert "models.yaml" in str(err.value)


# ------------------------------ invalid roles ------------------------------ #
@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (_set("candidates", ["kws_fc", "kws_tc", "ae_512", "ae_256"]), r"no role.*ae_256s"),
        (_set("candidates", ["kws_fc", "kws_tc", "ae_512", "ae_256", "ae_256s", "ds_cnn"]),
         "more than one role"),
        (_set("candidates", ["kws_fc", "kws_tc", "ae_512", "ae_256", "ae_256s", "resnet"]),
         r"unknown model.*resnet"),
        (_set("reference_only.ds_cnn", ""), r"reference_only\.ds_cnn"),
        (_set("reference_only", ["ds_cnn", "ae_640"]), "reference_only"),
        (_delete("candidates"), r"missing key.*candidates"),
    ],
)
def test_invalid_roles_raises(tmp_path: Path, mutate: Mutation, match: str) -> None:
    path = _mutated(MODEL_ROLES_PATH, tmp_path, mutate)
    with pytest.raises(ConfigError, match=match) as err:
        load_models(load_hardware(), roles_path=path)
    assert "model_roles.yaml" in str(err.value)
