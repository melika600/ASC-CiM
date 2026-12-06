"""Tests for scripts/plot_mapping.py: the plotted data equals routing.json."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from ascim.utils.config import load_hardware, load_models
from ascim.utils.provenance import REPO_ROOT

MODELS = load_models(load_hardware())


def _script() -> ModuleType:
    """Import scripts/plot_mapping.py (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(
        "plot_mapping", REPO_ROOT / "scripts" / "plot_mapping.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def routing_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """routing.json of kws_fc and ae_256s, written by scripts/map.py."""
    root = tmp_path_factory.mktemp("runs")
    files = {}
    for model in ("kws_fc", "ae_256s"):
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "map.py"), "--model", model,
                        "--runs-root", str(root)], check=True, capture_output=True)
        (files[model],) = root.glob(f"*map_{model}_*/routing.json")
    return files


@pytest.mark.parametrize("model", ["kws_fc", "ae_256s"])
def test_plotted_totals_equal_routing_json(model: str, routing_files: dict[str, Path],
                                           tmp_path: Path) -> None:
    pm = _script()
    raw = json.loads(routing_files[model].read_text())
    record = pm.make_figures([routing_files[model]], [], tmp_path)
    entry = record["models"][model]
    assert [r["summary"]["scheme"] for r in raw["reports"]] == ["A", "B"]
    for report in raw["reports"]:
        summary, scheme = report["summary"], report["summary"]["scheme"]
        tiles = [t for layer in report["layers"] for t in layer["tiles"]]
        totals = entry["tiles"][scheme]["totals"]
        assert totals["tiles"] == summary["tiles"] == len(tiles)
        assert totals["tiles"] == MODELS[model].expected_tiles[scheme]      # Table I oracle
        assert totals["rows_driven"] == summary["active_rows"]
        assert totals["reference_columns"] == summary["ref_cols"]
        assert totals["encoders"] == report["layers"][0]["n_in"]
        assert totals["readouts"] == sum(layer["n_out"] for layer in report["layers"])
        assert totals["fits"] == {str(b): f for b, f in summary["fits"].items()}
        for drawn, layer in zip(entry["tiles"][scheme]["layers"], report["layers"], strict=True):
            assert drawn["n_tiles"] == layer["r"] * layer["c"] == len(layer["tiles"])
            assert f"{layer['n_in']}×{layer['n_out']} → {layer['r']}×{layer['c']}" in drawn["label"]
        flow = entry["routing"][scheme]
        layer = next(x for x in report["layers"] if x["name"] == flow["layer"])
        assert flow["totals"]["tiles"] == len(layer["tiles"])
        assert flow["totals"]["inputs"] == layer["n_in"]
        assert flow["totals"]["readouts"] == layer["n_out"]
        assert flow["totals"]["partial_sums"] == sum(c["partial_sums"] for c in layer["combiners"])
        assert len(flow["edges"]) == 2 * len(layer["tiles"])    # one in and one out per tile
        summary_row = next(m for m in record["summary"]["models"] if m["model"] == model)
        assert summary_row["tiles"][scheme] == summary["tiles"]
    assert record["summary"]["budgets"] == [16, 24, 32]
    for name in (f"map_{pm.slug(model)}_tiles", f"map_{pm.slug(model)}_routing", "map_summary"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0
