"""Tests for ascim.mapping.routing and scripts/map.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ascim.mapping.onnx_import import import_onnx, to_model_spec
from ascim.mapping.routing import COMBINER, DIRECT, render_markdown, routing_report
from ascim.models.mlp import build_mlp, export_onnx
from ascim.utils.config import (
    HardwareConfig,
    ModelSpec,
    load_hardware,
    load_models,
    load_workloads,
)
from ascim.utils.provenance import REPO_ROOT

HW: HardwareConfig = load_hardware()
MODELS: dict[str, ModelSpec] = load_models(HW)
WORKLOADS = load_workloads(MODELS)
DENSE_MODELS = [n for n, m in MODELS.items() if all(x.type == "dense" for x in m.layers)]


def test_row_split_appears_as_combiner() -> None:
    fc1 = routing_report(MODELS["kws_fc"], "A", HW).layers[0]
    assert (fc1.r, fc1.c) == (8, 1)
    assert fc1.fan_outs == ()
    (comb,) = fc1.combiners
    assert comb.kind == COMBINER and comb.partial_sums == 8
    assert comb.tiles == tuple(range(8)) and comb.outputs == (0, 128)
    assert "inverted stream" in fc1.input_drive and fc1.reference is None
    assert [t.inputs for t in fc1.tiles][:2] == [(0, 64), (64, 128)]
    assert fc1.tiles[-1].inputs == (448, 490) and fc1.tiles[-1].rows_used == 84


def test_column_split_appears_as_fan_out() -> None:
    report = routing_report(MODELS["ae_640"], "A", HW)
    out = report.layers[-1]
    assert (out.name, out.r, out.c) == ("Out", 2, 5)
    first = out.tiles[0].index
    assert first == 35 - 10  # tiles are indexed globally in layer order
    assert [(f.row_block, f.degree, f.inputs) for f in out.fan_outs] == [
        (0, 5, (0, 64)), (1, 5, (64, 128))]
    assert out.fan_outs[0].tiles == tuple(range(first, first + 5))
    assert out.fan_outs[1].tiles == tuple(range(first + 5, first + 10))
    assert len(out.combiners) == 5
    for b, comb in enumerate(out.combiners):
        assert comb.kind == COMBINER and comb.partial_sums == 2
        assert comb.tiles == (first + b, first + 5 + b)
        assert comb.outputs == (128 * b, 128 * (b + 1))
    assert (out.activation, out.sink) == ("none → host", "host")


def test_direct_layer_and_scheme_b_reference() -> None:
    report = routing_report(MODELS["kws_fc"], "B", HW)
    fc2 = report.layers[1]
    (comb,) = fc2.combiners
    assert comb.kind == DIRECT and comb.partial_sums == 1 and fc2.fan_outs == ()
    assert fc2.reference is not None and "c = 0.5" in fc2.reference
    assert fc2.input_drive == "each input stream drives 1 row"
    assert (fc2.source, fc2.sink) == ("FC1", "FC3")
    assert report.layers[0].source == "host"
    assert fc2.activation.startswith("relu → M7")
    (tile,) = fc2.tiles
    assert (tile.cols_used, tile.ref_cols, tile.active_cols) == (128, 1, 129)


@pytest.mark.parametrize("name", DENSE_MODELS)
@pytest.mark.parametrize("scheme", ["A", "B"])
def test_summary_row_matches_tiles(name: str, scheme: str) -> None:
    spec = MODELS[name]
    report = routing_report(spec, scheme, HW)
    s = report.summary
    tiles = [t for layer in report.layers for t in layer.tiles]
    assert s.tiles == len(tiles) == spec.expected_tiles[scheme]
    assert [t.index for t in tiles] == list(range(s.tiles))
    assert s.active_rows == sum(t.rows_used for t in tiles)
    assert s.ref_cols == (s.tiles if scheme == "B" else 0)
    assert s.active_cols == sum(t.cols_used for t in tiles) + s.ref_cols
    k = HW.scheme(scheme).rows_per_input
    assert s.utilization == pytest.approx(
        k * spec.weights / (s.tiles * HW.tile.rows * HW.tile.cols))
    assert s.physical_utilization == pytest.approx(
        k * spec.weights / (s.tiles * 136 * (136 if scheme == "A" else 137)))
    assert s.physical_utilization < s.utilization
    assert s.bias == "column offset current (assumption)"
    assert "once per output column" in s.bias_rule
    assert all(layer.bias == f"{s.bias}, no crossbar row, {s.bias_rule}"
               for layer in report.layers)
    assert s.fits == {b: s.tiles <= b for b in (32, 24, 16)}
    assert (s.physical_rows, s.physical_cols) == (136, 136 if scheme == "A" else 137)
    assert (s.role, s.role_reason) == (spec.role, spec.role_reason)
    # every input and output of every layer is routed exactly once
    for layer in report.layers:
        covered = sorted({t.inputs for t in layer.tiles})
        assert covered[0][0] == 0 and covered[-1][1] == layer.n_in
        assert sum(c.outputs[1] - c.outputs[0] for c in layer.combiners) == layer.n_out
        assert len(layer.combiners) == layer.c
        assert len(layer.fan_outs) == (layer.r if layer.c > 1 else 0)


def test_summary_values_kws_fc() -> None:
    a = routing_report(MODELS["kws_fc"], "A", HW).summary
    b = routing_report(MODELS["kws_fc"], "B", HW).summary
    assert (a.active_rows, a.active_cols) == (980 + 256 + 256, 8 * 128 + 2 * 128 + 2 * 12)
    assert (b.active_rows, b.active_cols) == (490 + 128 + 128, 4 * 129 + 129 + 13)


def test_ds_cnn_has_no_routing_report() -> None:
    with pytest.raises(ValueError, match="dense layers only"):
        routing_report(MODELS["ds_cnn"], "A", HW)


def test_markdown_summary_first_and_host_note(tmp_path: Path) -> None:
    spec = MODELS["kws_tc"]
    path = export_onnx(build_mlp(spec), torch.zeros(1, 100), tmp_path / "kws_tc.onnx")
    imported = import_onnx(path)
    from_onnx = to_model_spec(imported, "kws_tc", spec.role, spec.role_reason)
    reports = [
        routing_report(from_onnx, s, HW, imported=imported, workload=WORKLOADS["kws_tc"])
        for s in ("A", "B")
    ]
    assert [r.summary.tiles for r in reports] == [5, 4]
    assert reports[0].opset == 17
    assert reports[0].layers[0].onnx_nodes == imported.layers[0].onnx_nodes != ()
    text = render_markdown(reports)
    assert text.index("## Summary") < text.index("per-layer detail")
    assert "host: average over 20 windows" in text
    assert text.index("host: average") < text.index("per-layer detail")
    assert ("host: window: 10 frames × 10 coefficients, stride 2 frames → 20 windows of 100 "
            "inputs (from 49 frames)") in text
    # host steps and passes per inference come from configs/workloads.yaml (the cost model uses the passes)
    assert "Passes per inference: 20" in text
    assert reports[0].passes_per_inference == reports[0].to_dict()["passes_per_inference"] == 20
    fc = routing_report(MODELS["kws_fc"], "A", HW, workload=WORKLOADS["kws_fc"])
    assert fc.passes_per_inference == 1 and "Passes per inference: 1" in render_markdown([fc])
    assert fc.host_notes == ("flatten 49 frames × 10 coefficients → 490 inputs",)
    assert routing_report(MODELS["ae_640"], "A", HW).passes_per_inference == 1   # no workload entry
    assert "| A | 5 |" in text and "| B | 4 |" in text
    assert "Utilization = weight cells / (tiles × 128 × 128)" in text
    assert "Physical utilization = weight cells / (tiles × physical rows × physical cols)" in text
    assert "- Bias: column offset current (assumption), added once per output column" in text
    assert "Active rows contain no bias rows." in text
    assert text.index("Active rows contain no bias rows.") < text.index("per-layer detail")
    assert "ONNX opset: 17" in text and "### L1: 100 × 64, 2 tile(s) (2×1)" in text
    assert "2 partial sums of tiles [0, 1] combined by M8/KCL → outputs 0–63" in text
    json.dumps(reports[0].to_dict())  # serializable


def test_map_cli(tmp_path: Path) -> None:
    spec = MODELS["ae_640"]
    onnx_path = export_onnx(build_mlp(spec), torch.zeros(1, 640), tmp_path / "ae_640.onnx")
    script = str(REPO_ROOT / "scripts" / "map.py")
    runs = tmp_path / "runs"
    subprocess.run([sys.executable, script, "--onnx", str(onnx_path), "--runs-root", str(runs)],
                   check=True, capture_output=True)
    subprocess.run([sys.executable, script, "--model", "ds_cnn", "--scheme", "B",
                    "--runs-root", str(runs)], check=True, capture_output=True)
    (ae_dir,) = runs.glob("*_map_ae_640_*")
    (ds_dir,) = runs.glob("*_map_ds_cnn_*")
    for name in ("config.yaml", "seed", "git_commit", "env.json", "metrics.json",
                 "routing.json", "routing.md"):
        assert (ae_dir / name).exists(), name
    metrics = json.loads((ae_dir / "metrics.json").read_text())
    assert metrics["summary"]["A"]["tiles"] == 35 and metrics["summary"]["B"]["tiles"] == 18
    assert metrics["summary"]["A"]["role"] == "reference_only"  # role found by name
    routing = json.loads((ae_dir / "routing.json").read_text())
    assert [r["summary"]["scheme"] for r in routing["reports"]] == ["A", "B"]
    assert (ae_dir / "routing.md").read_text().startswith("# Routing report: ae_640")
    # DS-CNN: tile counts and fit only
    assert not (ds_dir / "routing.md").exists()
    ds = json.loads((ds_dir / "metrics.json").read_text())
    assert ds["fit"]["B"]["tiles"] == 26 and "summary" not in ds
