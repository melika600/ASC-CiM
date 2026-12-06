"""Map a model to tiles and write the routing report (L2).

Usage:
    python scripts/map.py --onnx model.onnx --name my_model [--scheme both]
    python scripts/map.py --model kws_fc [--scheme A]
    python scripts/map.py --model kws_tc
    python scripts/map.py --model kws_fc --tile 64      (tile sizes: tile.sizes in hardware.yaml)

Writes ``routing.json``, ``routing.md`` and the summary (``metrics.json``) to
``<runs-root>/<timestamp>_map_<name>_<suffix>/``. Models with conv/depthwise
layers (``--model ds_cnn``) get tile counts and the fit summary only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from ascim.mapping.onnx_import import ROLE_UNASSIGNED, import_onnx, to_model_spec
from ascim.mapping.routing import render_markdown, routing_report
from ascim.mapping.fabric import superset_tile
from ascim.mapping.tiles import fit_report, map_model
from ascim.mapping.utilization import utilization_summary
from ascim.utils.config import load_hardware, load_model_roles, load_models, load_workloads
from ascim.utils.logging import get_logger
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, create_run_dir, write_metrics


def main() -> Path:
    """Run the mapper and return the run directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--onnx", type=Path, help="ONNX file to import")
    source.add_argument("--model", help="model name in configs/models.yaml")
    parser.add_argument("--name", help="model name for an ONNX import (default: file stem)")
    parser.add_argument("--scheme", choices=["A", "B", "both"], default="both")
    parser.add_argument("--tile", type=int, default=None,
                        help="tile size (rows = cols; redundancy = size/16); default: hardware.yaml. "
                             "models.yaml stays the tile-count oracle for the hardware.yaml size only")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()

    hw = load_hardware()
    schemes = ["A", "B"] if args.scheme == "both" else [args.scheme]
    imported = None
    if args.onnx is not None:
        imported = import_onnx(args.onnx)
        name = args.name or args.onnx.stem
        role, reason = load_model_roles().get(name, (ROLE_UNASSIGNED, None))
        spec = to_model_spec(imported, name, role, reason)
    else:
        models = load_models(hw)
        if args.model not in models:
            parser.error(f"unknown model {args.model!r}; available: {sorted(models)}")
        spec = models[args.model]
        name = spec.name

    workload = load_workloads().get(name)    # host steps and passes per inference
    if args.tile is not None:                # after load_models: the oracle is checked at the file's size
        if args.tile not in hw.tile.sizes:
            parser.error(f"--tile must be one of {list(hw.tile.sizes)} (tile.sizes in hardware.yaml)")
        hw = hw.with_tile_size(args.tile)
    config = {
        "task": "map", "model": name, "schemes": schemes, "tile_size": hw.tile.rows,
        "onnx": str(args.onnx) if args.onnx else None,
        "workload": None if workload is None else dataclasses.asdict(workload),
        "hardware": dataclasses.asdict(hw),
    }
    run_dir = create_run_dir(f"map_{name}", config, seed=0, runs_root=args.runs_root)
    logger = get_logger(run_dir)

    fits = {s: fit_report(map_model(spec, s, hw), hw) for s in schemes}
    metrics: dict[str, object] = {
        "model": name,
        "fit": {s: dataclasses.asdict(f) for s, f in fits.items()},
    }
    for s, f in fits.items():
        logger.info("%s scheme %s: %s", name, s, f.describe())
    metrics["tile_size"] = hw.tile.rows
    metrics["utilization"] = {
        s: dataclasses.asdict(utilization_summary(map_model(spec, s, hw), hw)) for s in schemes}
    metrics["superset_physical_tile"] = list(superset_tile(hw))

    if all(layer.type == "dense" for layer in spec.layers):
        reports = [
            routing_report(spec, s, hw, imported=imported, workload=workload)
            for s in schemes
        ]
        (run_dir / "routing.json").write_text(
            json.dumps({"reports": [r.to_dict() for r in reports]}, indent=2) + "\n"
        )
        (run_dir / "routing.md").write_text(render_markdown(reports) + "\n")
        metrics["summary"] = {r.summary.scheme: dataclasses.asdict(r.summary) for r in reports}
        logger.info("routing report written to %s", run_dir)
    else:
        logger.info("%s has conv/depthwise layers: tile counts only, no routing report", name)
    write_metrics(run_dir, metrics)
    return run_dir


if __name__ == "__main__":
    main()
