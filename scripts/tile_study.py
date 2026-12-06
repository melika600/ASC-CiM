"""Tile-size study: tile counts, utilization, fabric fit and column currents.

Usage:
    python scripts/tile_study.py [--out reports/tiles] [--device cpu]

For every tile size in ``tile.sizes`` of ``configs/hardware.yaml`` (rows =
cols = size, redundancy = size/16), every scheme and every model of
``configs/models.yaml``. Writes a run directory with ``metrics.json`` (all
values, per-tile detail included) and ``summary_tile_study.md``; ``--out``
copies the markdown there. Column currents use only values present in
``hardware.yaml``; anything that needs a TODO value is "not evaluated".
The typical current also needs trained weights: the seed-0 float runs named
in ``configs/sweeps/<model>_full.yaml`` (KWS models), at the default effects.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

from ascim.cost.column_current import (
    NOT_EVALUATED,
    ColumnCurrents,
    as_text,
    missing_inputs,
    typical_currents,
    worst_case_currents,
)
from ascim.mapping.fabric import fabric_budgets, fabric_entries, superset_tile
from ascim.mapping.tiles import map_model
from ascim.mapping.utilization import io_counts, utilization_summary
from ascim.utils.config import HardwareConfig, ModelSpec, load_hardware, load_models
from ascim.utils.logging import get_logger
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, REPO_ROOT, create_run_dir, write_metrics

SWEEPS = REPO_ROOT / "configs" / "sweeps"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows), ""]


def _current_summary(c: ColumnCurrents) -> dict[str, Any]:
    return {"model": c.model, "scheme": c.scheme, "tile_size": c.tile_size, "kind": c.kind,
            "max_tile_column_uA": c.max_tile_column_uA, "max_combined_uA": c.max_combined_uA,
            "max_combined_g_uS": c.max_combined_g_uS,
            "max_tile_column_g_uS": c.max_tile_column_g_uS,
            "max_combined_both_rows_g_uS": c.max_combined_both_rows_g_uS,
            "flagged_combined_columns": c.flagged,
            "total_g_uS": c.total_g_uS, "total_i_uA": c.total_i_uA, "limit_uA": c.limit_uA,
            "missing": list(c.missing),
            "tiles": [dataclasses.asdict(t) for t in c.tiles],
            "combined": [dataclasses.asdict(t) for t in c.combined]}


def typical_for_model(name: str, spec: ModelSpec, scheme: str, hw: HardwareConfig,
                      device: str) -> ColumnCurrents | None:
    """Typical currents from the model's seed-0 float checkpoint, or ``None`` without one."""
    sweep_file = SWEEPS / f"{name}_full.yaml"
    if not sweep_file.exists() or hw.circuit.stream_encoding is None:
        return None
    import torch

    from ascim.data.kws_cache import open_cache
    from ascim.data.kws_config import load_kws_config
    from ascim.hw.effects import HwEffects
    from ascim.sweep.config import load_sweep_config
    from ascim.sweep.runner import _Parts, calibrated_model
    from ascim.utils.checkpoint import load_run_checkpoint

    cache = open_cache(load_kws_config())
    if cache is None:
        return None
    run = REPO_ROOT / load_sweep_config(sweep_file, load_hardware()).float_runs[0]
    if not (run / "checkpoints" / "folded.pt").exists():
        return None
    dev = torch.device(device)
    parts = _Parts(cache, dev)
    model, _, _ = calibrated_model(load_run_checkpoint(run), spec, hw, scheme,
                                   HwEffects.from_defaults(hw), cache, parts, 0, dev)
    return typical_currents(model, parts.get("val")[0], hw, name)


def study(hw: HardwareConfig, models: dict[str, ModelSpec], device: str = "cpu") -> dict[str, Any]:
    """All tables of the study as plain data."""
    out: dict[str, Any] = {"tile_sizes": list(hw.tile.sizes), "schemes": sorted(hw.schemes),
                           "counts": [], "utilization": [], "fabric": [], "superset_tile": {},
                           "worst_case": [], "typical": []}
    for size in hw.tile.sizes:
        sized = hw.with_tile_size(size)
        out["superset_tile"][size] = list(superset_tile(sized))
        for scheme in sorted(hw.schemes):
            for name, spec in models.items():
                mapping = map_model(spec, scheme, sized)
                io = io_counts(mapping, spec)
                out["counts"].append({"model": name, "scheme": scheme, "tile_size": size,
                                      "tiles": mapping.tiles, **dataclasses.asdict(io)})
                out["utilization"].append(dataclasses.asdict(utilization_summary(mapping, sized)))
                out["worst_case"].append(_current_summary(worst_case_currents(mapping, sized)))
                typical = typical_for_model(name, spec, scheme, sized, device)
                if typical is not None:
                    out["typical"].append(_current_summary(typical))
            for entry in fabric_entries(models, scheme, sized):
                out["fabric"].append({**dataclasses.asdict(entry), "label": entry.label})
    out["budgets"] = {str(b): label for b, label in fabric_budgets(hw).items()}
    out["missing_worst_case"] = missing_inputs(hw)
    out["missing_typical"] = missing_inputs(hw, typical=True)
    return out


def render(data: dict[str, Any], hw: HardwareConfig) -> str:
    """The study as markdown."""
    sizes, schemes = data["tile_sizes"], data["schemes"]
    models = list(dict.fromkeys(r["model"] for r in data["counts"]))
    cell = {(r["model"], r["scheme"], r["tile_size"]): r for r in data["counts"]}
    util = {(r["model"], r["scheme"], r["tile_size"]): r for r in data["utilization"]}
    worst = {(r["model"], r["scheme"], r["tile_size"]): r for r in data["worst_case"]}
    typical = {(r["model"], r["scheme"], r["tile_size"]): r for r in data["typical"]}
    u = hw.utilization
    lines = ["# Tile-size study", "",
             f"Tile sizes {sizes} (rows = cols = size, redundancy = size/16), schemes "
             f"{schemes}. `configs/models.yaml` is the tile-count oracle for {hw.tile.rows} only; "
             "the other sizes are checked against independent closed-form counts in the tests.", "",
             "The sweep accuracies (KWS-FC, KWS-TC) do not depend on the tile size in the current model: "
             "a row-split layer is summed losslessly by KCL across its row tiles and quantized "
             "once per layer. Only the Scheme B reference-column noise is per tile. No sweep was "
             "rerun for this study.", "",
             "## Tiles per model", ""]
    lines += _table(["Model", *[f"{s} @ {n}" for n in sizes for s in schemes]],
                    [[m, *[str(cell[m, s, n]["tiles"]) for n in sizes for s in schemes]]
                     for m in models])
    lines += ["## Tile utilization", "",
              f"Classes by programmed weight cells / logical cells of the tile: full ≥ "
              f"{100 * u.full_min:g} %, half {100 * u.half_min:g}–{100 * u.full_min:g} %, sparse "
              f"< {100 * u.half_min:g} %. Physical = weight cells / (tiles × physical rows × "
              "physical cols of the scheme).", ""]
    lines += _table(["Model", "Scheme", "Tile", "Tiles", "Full", "Half", "Sparse",
                     "Weight cells / logical", "Weight cells / physical"],
                    [[m, s, str(n), str(r["tiles"]), str(r["full"]), str(r["half"]),
                      str(r["sparse"]), f"{100 * r['logical_utilization']:.1f} %",
                      f"{100 * r['physical_utilization']:.1f} %"]
                     for m in models for s in schemes for n in sizes
                     for r in [util[m, s, n]]])
    budgets = data["budgets"]
    lines += ["## Fabric fit", "",
              "Fit by tile count, no tile reuse; pairs are one KWS candidate plus one AE "
              "candidate. A budget counts tiles of the listed size, so the logical cells "
              "(tiles × size²) give the comparison at equal area. Input encoders = inputs of "
              "the first layer only (hidden layers take their streams from the previous "
              "readouts). Row drivers = physical crossbar rows that carry a stream, over all "
              "tiles (both rows of a Scheme A pair; a column-split layer drives the rows of every "
              "column tile).", "",
              "Readout assumptions: with the M8/KCL combiner a row-split layer has one readout "
              "per output column, after the combiner, so readouts = Σ n_out over the layers (the "
              "same for both schemes and every tile size). The alternative column counts one "
              "readout per tile column, with the streams combined after the readout. Scheme B "
              "reference columns (one per tile) are listed on their own and are not counted as "
              "readouts: whether they need a readout is an open circuit question (the "
              "subtraction can be done in the current domain before the readout).", ""]
    lines += _table(["Model(s)", "Scheme", "Tile", "Tiles", *[f"Fits {b}" for b in budgets.values()],
                     "Input encoders", "Row drivers", "Readouts",
                     "Alternative: readout per tile, streams combined after readout",
                     "Reference columns", "Logical cells"],
                    [[e["label"], e["scheme"], str(e["tile_size"]), str(e["tiles"]),
                      *["yes" if e["fits"][int(b)] else "no" for b in budgets],
                      str(e["input_encoders"]), str(e["row_drivers"]),
                      str(e["readouts"]), str(e["readouts_per_tile"]),
                      str(e["reference_columns"]),
                      f"{e['logical_cells']:,}"]
                     for e in sorted(data["fabric"], key=lambda e: (
                         len(e["models"]), [models.index(m) for m in e["models"]],
                         e["scheme"], e["tile_size"]))])
    lines += ["## Configurable tile", "",
              "Physical tile that runs either scheme: interleaved G+/G− rows for Scheme A inside "
              "the logical rows, plus the Scheme B reference column.", ""]
    lines += _table(["Tile", "Physical rows × cols (superset)"],
                    [[str(n), "×".join(map(str, data["superset_tile"][n]))] for n in sizes])
    c, d = hw.circuit, hw.device
    lines += ["## Column current", "",
              "Worst case per column = inputs × G_max × V_read with every input fully on. In "
              "Scheme A the two rows of a pair are driven by complementary streams (duty d and "
              "1 − d), so a pair conducts at most max(G+, G−) ≤ G_max and counts once, as a "
              "Scheme B cell does. The value with both rows of every pair on (rows × G_max) is "
              "listed only as an upper bound. **The combined current after the M8/KCL combiner "
              "is the binding value** (one readout per output column of a row-split layer). "
              "**The combined value does not depend on the tile size; only the per-tile value "
              "does.** A column is flagged above modulator_i_max / current_scale. Values are in "
              "µS (column conductance) until `circuit.v_read` is set; currents in µA are then "
              "conductance × V_read.", "",
              f"Inputs (`configs/hardware.yaml`): g_lrs_uS = {as_text(d.g_lrs_uS)}, g_hrs_uS = "
              f"{as_text(d.g_hrs_uS)}, v_read = {as_text(c.v_read, 3)}, modulator_i_max = "
              f"{as_text(c.modulator_i_max)}, current_scale = {as_text(c.current_scale, 3)}, "
              f"stream_encoding = {c.stream_encoding or NOT_EVALUATED}.",
              f"Missing for the worst case: {', '.join(data['missing_worst_case']) or 'nothing'}. "
              f"Missing for the typical case: {', '.join(data['missing_typical']) or 'nothing'}.",
              ""]
    rows = []
    for m in models:
        for n in sizes:
            for s in schemes:
                w = worst[m, s, n]
                t = typical.get((m, s, n))
                rows.append([
                    m, s, str(n), str(max(x["inputs_per_column"] for x in w["tiles"])),
                    as_text(w["max_tile_column_g_uS"], 0),
                    str(max(x["inputs_per_column"] for x in w["combined"])),
                    as_text(w["max_combined_g_uS"], 0),
                    as_text(w["max_combined_both_rows_g_uS"], 0),
                    as_text(w["max_combined_uA"]), as_text(w["flagged_combined_columns"]),
                    as_text(None if t is None else t["max_combined_g_uS"], 0),
                ])
    lines += _table(["Model", "Scheme", "Tile", "Inputs per tile column (max)",
                     "Per tile column, worst (µS)", "Inputs per combined column (max)",
                     "Combined, worst (µS) — binding",
                     "Combined, both rows on (µS) — upper bound only",
                     "Combined, worst (µA) — binding", "Flagged combined columns",
                     "Combined, typical (µS)"], rows)
    lines += ["### Scheme A / Scheme B, total over all active columns", "",
              "Ratio of the total conductance. Worst case: one G_max per input in both schemes; "
              "Scheme B adds its reference columns at (G_min + G_max)/2. Typical: per pair "
              "d·G+ + (1 − d)·G− in Scheme A; d·G per cell plus the reference column in Scheme B; "
              "it needs the stream encoding and trained weights.", ""]
    ratio_rows = []
    for m in models:
        for n in sizes:
            a, b = worst[m, "A", n], worst[m, "B", n]
            ta, tb = typical.get((m, "A", n)), typical.get((m, "B", n))
            ok = a["total_g_uS"] is not None and b["total_g_uS"] is not None
            t_ok = ta is not None and tb is not None and ta["total_g_uS"] and tb["total_g_uS"]
            ratio_rows.append([
                m, str(n), as_text(a["total_g_uS"], 0), as_text(b["total_g_uS"], 0),
                as_text(a["total_g_uS"] / b["total_g_uS"] if ok else None, 2),
                as_text(ta["total_g_uS"] / tb["total_g_uS"] if t_ok else None, 2)])
    lines += _table(["Model", "Tile", "A total, worst (µS)", "B total, worst (µS)",
                     "A / B, worst", "A / B, typical"], ratio_rows)
    return "\n".join(lines)


def main() -> Path:
    """Run the study; return the run directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="folder under reports/ for a copy of the markdown")
    parser.add_argument("--device", default="cpu", help="device for the typical-current pass")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()
    hw = load_hardware()
    models = load_models(hw)                  # oracle check at the project tile size
    config = {"task": "tile_study", "tile_sizes": list(hw.tile.sizes),
              "hardware": dataclasses.asdict(hw), "models": sorted(models)}
    run_dir = create_run_dir("tile_study", config, seed=0, runs_root=args.runs_root)
    logger = get_logger(run_dir)
    data = study(hw, models, args.device)
    text = render(data, hw)
    (run_dir / "summary_tile_study.md").write_text(text + "\n")
    write_metrics(run_dir, json.loads(json.dumps(data)))
    logger.info("tile study written to %s", run_dir)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_dir / "summary_tile_study.md", args.out / "tile_study.md")
        logger.info("copied to %s", args.out)
    return run_dir


if __name__ == "__main__":
    main()
