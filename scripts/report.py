"""Build the report folder of a finished sweep from its summary run directory.

Usage:
    python scripts/report.py --sweep runs/<..._summary_...> [--ablation runs/<..._summary_...>] \
        [--compare runs/<..._summary_... of another model>] --out reports/kws_fc

Nothing is trained or evaluated: the findings and the plots are rebuilt from
the summary rows stored in ``metrics.json`` of the summary run(s), and the
summary markdown files are copied. The run directories are not modified.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import yaml

from ascim.mapping.tiles import map_model
from ascim.sweep.config import load_sweep_config
from ascim.sweep.report import METRIC_NAME, plot_effect, render_findings, swept_effects
from ascim.utils.config import HardwareConfig, load_hardware, load_models, load_workloads
from ascim.utils.provenance import REPO_ROOT


def _load(run_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """``config.yaml`` and ``metrics.json`` of a summary run directory."""
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    if config.get("task") != "sweep_summary":
        raise ValueError(f"{run_dir} is not a sweep summary run")
    return config, json.loads((run_dir / "metrics.json").read_text())


def _source(run_dir: Path, metrics: dict[str, Any]) -> str:
    shown = run_dir.resolve()
    if shown.is_relative_to(REPO_ROOT):
        shown = shown.relative_to(REPO_ROOT)
    commits = ", ".join(c[:7] for c in metrics["git_commits"])
    clean = "yes" if metrics["all_runs_one_commit_and_clean"] else "no"
    return (f"- `{shown}`: {len(metrics['raw'])} runs, git commit(s) {commits}, "
            f"one commit and clean tree: {clean}")


def _label(model: str) -> str:
    return model.upper().replace("_", "-")


def _entry(model: str, rows: list[dict[str, Any]], hw: HardwareConfig) -> dict[str, Any]:
    """One model of the comparison table: its sweep rows, tiles per scheme and passes."""
    spec = load_models(hw)[model]
    workload = load_workloads().get(model)
    return {"label": _label(model), "rows": rows,
            "tiles": {s: map_model(spec, s, hw).tiles for s in sorted(hw.schemes)},
            "passes": 1 if workload is None else workload.passes_per_inference}


def build_report(sweep_dir: Path, out: Path, ablation_dir: Path | None = None,
                 compare_dir: Path | None = None) -> Path:
    """Write findings.md, the per-effect plots and copies of the summary markdown to ``out``.

    ``compare_dir``: the summary run of another model's full sweep; adds the
    model-vs-model table (this model first).
    """
    hw = load_hardware()
    config, metrics = _load(sweep_dir)
    rows = metrics["rows"]
    model = load_sweep_config(REPO_ROOT / config["sweep_file"], hw).model
    comparison, notes = None, []
    workload = load_workloads().get(model)
    if workload is not None and workload.passes_per_inference > 1:
        notes.append(f"Cell noise: the {workload.passes_per_inference} windows of an inference "
                     "share one noise instance per chip (the programmed conductances are the "
                     "same for every window), in training and in evaluation.")
    n_seeds = len(config["seeds"])
    out.mkdir(parents=True, exist_ok=True)
    sources = [_source(sweep_dir, metrics)]
    ablation_rows = None
    if ablation_dir is not None:
        ablation_config, ablation_metrics = _load(ablation_dir)
        ablation_rows = ablation_metrics["rows"]
        sources.append(_source(ablation_dir, ablation_metrics))
        shutil.copy2(ablation_dir / f"summary_{ablation_config['sweep']}.md", out)
    shutil.copy2(sweep_dir / f"summary_{config['sweep']}.md", out)
    metric = metrics.get("metric", "accuracy")        # "auc" for anomaly-detection sweeps
    for effect in swept_effects(rows):
        plot_effect(rows, effect, out / f"{metric}_vs_{effect}.png",
                    f"{model}: {METRIC_NAME[metric]} vs {effect} ({n_seeds} seed(s))",
                    hw.accuracy_tolerance, metric=metric)
    if compare_dir is not None:
        other_config, other_metrics = _load(compare_dir)
        other = load_sweep_config(REPO_ROOT / other_config["sweep_file"], hw).model
        comparison = [_entry(model, rows, hw), _entry(other, other_metrics["rows"], hw)]
        sources.append(_source(compare_dir, other_metrics))
    text = render_findings(config["sweep"], rows, hw.accuracy_tolerance, n_seeds,
                           config["finetune_epochs"], ablation_rows, _label(model),
                           comparison, notes, metric=metric)
    text += "\n".join(["", "## Sources", "", *sources]) + "\n"
    (out / "findings.md").write_text(text)
    return out


def main() -> Path:
    """Build the report folder; return its path."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", type=Path, required=True, help="summary run of the full sweep")
    parser.add_argument("--ablation", type=Path, help="summary run of the ablation sweep")
    parser.add_argument("--compare", type=Path,
                        help="summary run of another model's full sweep, for the comparison table")
    parser.add_argument("--out", type=Path, required=True, help="folder under reports/")
    args = parser.parse_args()
    out = build_report(args.sweep, args.out, args.ablation, args.compare)
    print(f"report: {out}")
    return out


if __name__ == "__main__":
    main()
