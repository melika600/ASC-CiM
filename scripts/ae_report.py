"""AE-256S report: findings.md and ae_sigma.png from the stored runs.

Usage:
    python scripts/ae_report.py [--out reports/ae_256s]

Nothing is trained or evaluated. The tables are rebuilt from ``metrics.json``
of the sweep summary runs named in :data:`SWEEPS` (the newest summary of each
sweep under ``runs/``) and of the float runs; the run directories are not
modified. SUSPECT flags are copied as stored. Rule (e) (training loss flat at
the input variance) was added after some of the runs; for those it is applied
here to the stored training-loss history and reported in its own column.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ascim.sweep.checks import flat_loss_flags, load_ad_run_rules  # noqa: E402
from ascim.sweep.report import effect_lines  # noqa: E402
from ascim.utils.provenance import REPO_ROOT  # noqa: E402

RUNS = REPO_ROOT / "runs"
MODEL = "ae_256s"
# variant rows: label, sweep name, which evaluation of the sweep's default point is reported
VARIANTS = [
    ("BN-folded, no fine-tune", "ae_256s_ft_full_epochs", "before"),
    ("BN-folded, CLE, no fine-tune", "ae_256s_cle_noft", "before"),
    ("BN-free, no fine-tune", "ae_256s_ft_nobn", "before"),
    ("BN-free, CLE, no fine-tune", "ae_256s_ft_nobn_cle", "before"),
    ("BN-folded, 10 fine-tune epochs on 10 % of the vectors (1e-4 cosine)",
     "ae_256s_ft_subsample", "after"),
    ("BN-folded, 10 full fine-tune epochs (1e-4 cosine)", "ae_256s_ft_full_epochs", "after"),
    ("BN-free, QAT 100 epochs (1e-3 constant)", "ae_256s_qat", "after"),
    ("BN-free, 10 full fine-tune epochs (1e-4 cosine)", "ae_256s_ft_nobn", "after"),
    ("BN-free, CLE, 10 full fine-tune epochs (1e-4 cosine)", "ae_256s_ft_nobn_cle", "after"),
]
REDUCED = "ae_256s_reduced"
SCHEME_STYLE = {"A": ("#257de0", "o"), "B": ("#f47230", "s")}   # as scripts/kws_figures.py
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"

NORMALIZATION = """## Input normalization

The chip models use per-mel-bin normalization (128 means and stds from the training vectors).
Float cost on AE-640: per-mel-bin vs none 0.012 AUC (0.8429 vs 0.8546, seed 0; 3 seeds
0.8405 ± 0.0021), global vs none 0.006 (seed 0: 0.8485). Per-mel-bin is chosen for the bounded
per-bin input range: with one global scale, low-variance mel bins get few input levels at low
b_in.
"""

COLLAPSE_NOTE = """## Note: the constant-output level

A model whose output collapsed to a constant scores a clip by its input energy alone. The
collapsed Scheme B QAT run gives that level: AUC 0.6553 (per ID 0.666 / 0.711 / 0.545 / 0.700),
validation loss 0.937. In the reduced set, Scheme A at σ 10 % (both seeds: AUC 0.656 on every
chip, validation loss 0.94, training loss 1.005–1.008 in the last epochs) and Scheme B at σ 5 %
(seed 0: 0.656 on every chip; seed 1: 0.655–0.666) sit at this level: the fine-tuned network
has stopped reconstructing. Rule (e) did not flag them (the training loss, measured with
training noise, was within 0.01 of 1.0 for fewer than 5 consecutive epochs). Scheme B at σ 10 %
is below or at this level with a large chip-to-chip spread (per-chip AUC 0.44–0.76). The AUC at
these points is therefore not a measure of noise tolerance.
"""

DIAGNOSTIC = """## Why the weight grid fails (diagnostic evaluations)

The numbers in this section are diagnostic evaluations of seed 0 without fine-tuning (one
effect on at a time, clips calibrated through the hardware model); they are not stored runs.

One effect at a time, BN-folded AE-256S (float 0.8170), AUC Scheme A / Scheme B:

| Effects on | Without CLE | With CLE |
|---|---|---|
| b_out 8 alone | 0.8043 / 0.8043 | – |
| b_in 5 alone | 0.8139 / 0.8139 | – |
| b_out 8 + b_in 5 | 0.8073 / 0.8073 | – |
| b_w 3 alone | 0.6114 / 0.6613 | 0.6129 / 0.5170 |
| σ 10 % alone (5 chips) | 0.5648 / 0.5404 | 0.6650 / 0.5775 |

BN-free AE-256S (float 0.8391): b_w 3 alone 0.5871 / 0.6247 without CLE, 0.6494 / 0.6584 with
CLE; σ 10 % alone 0.5318 / 0.4488 and 0.5220 / 0.4673.

The conversions cost about 0.01 AUC; the 3-bit weight grid alone costs 0.16–0.25. Per-layer
weight statistics (max |W| / std, and the largest / smallest per-neuron range), before → after
cross-layer equalization (CLE, 20 sweeps):

| Layer | BN-folded max/std | BN-folded row spread | BN-free max/std | BN-free row spread |
|---|---|---|---|---|
| D1 | 26.7 → 11.4 | 162 → 16.9 | 10.3 → 9.8 | 34.6 → 18.6 |
| E2 | 47.6 → 24.8 | 100 → 19.3 | 25.3 → 22.1 | 154 → 23.1 |
| Bottleneck | 9.0 → 7.3 | 3.4 → 2.0 | 7.4 → 6.0 | 5.4 → 1.9 |
| Dd1 | 7.4 → 5.6 | 16.3 → 8.1 | 5.7 → 4.8 | 14.2 → 11.8 |
| Dd2 | 30.4 → 12.0 | 27.6 → 6.6 | 49.4 → 13.9 | 132 → 19.9 |
| Out | 7.6 → 7.9 | 4.0 → 3.5 | 15.5 → 8.1 | 8.1 → 4.1 |

For comparison, KWS-TC (BN-folded) has max/std 2.0–6.8. CLE on KWS-TC (seed 0, no fine-tune,
float 0.9215), accuracy without → with CLE: b_w 3 alone A 0.8906 → 0.9025, B 0.7851 → 0.8106;
σ 10 % alone A 0.2166 → 0.2934, B 0.1086 → 0.1289; default point A 0.8853 → 0.9012,
B 0.7814 → 0.8020. `hw_effects.weight_equalization` stays `none` by default.
"""


def _summary(sweep: str) -> tuple[Path, dict[str, Any]]:
    """The newest summary run of ``sweep`` and its metrics."""
    found = sorted(p for p in RUNS.glob(f"*_{sweep}_summary_*") if not p.name.endswith("_INVALID"))
    if not found:
        raise FileNotFoundError(f"no summary run of sweep {sweep} under {RUNS}")
    return found[-1], json.loads((found[-1] / "metrics.json").read_text())


def _point_metrics(sweep: str, scheme: str, point: str, seed: int) -> dict[str, Any]:
    """``metrics.json`` of the run a summary lists for (scheme, point, seed)."""
    _, summary = _summary(sweep)
    raw = next(r for r in summary["raw"]
               if (r["scheme"], r["point"], r["seed"]) == (scheme, point, seed))
    return json.loads((RUNS / raw["run_dir"] / "metrics.json").read_text())


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def variant_table() -> list[str]:
    """Default point, seed 0, per variant and scheme: AUC and drop below the variant's own float."""
    rules = load_ad_run_rules()
    lines = ["## Variants at the default point (seed 0)", "",
             "Default point: b_out 8, b_in 5, b_w 3, σ 0. AUC (mean over machine IDs) and the drop "
             "below the variant's own float model. \"Stored flags\": the SUSPECT flags in the run's "
             "metrics. \"Rule (e)\": the flat-loss rule applied here to the stored training-loss "
             "history (the rule was added after these runs).", "",
             "| Variant | Scheme | Float | AUC | Below float | Stored flags | Rule (e) |",
             "|---|---|---|---|---|---|---|"]
    for label, sweep, when in VARIANTS:
        for scheme in ("A", "B"):
            m = _point_metrics(sweep, scheme, "default", 0)
            auc = m[f"test_accuracy_{when}"]
            flags = m["suspect_before"] if when == "before" else m["suspect"]
            stored = "; ".join(f for f in flags if "flat at the input variance" not in f) or "–"
            flat = flat_loss_flags(m["history"], rules) if when == "after" else []
            lines.append(
                f"| {label} | {scheme} | {m['float_test_accuracy']:.4f} | {auc:.4f} | "
                f"{m['float_test_accuracy'] - auc:.4f} | {stored} | "
                f"{'collapsed: ' + flat[0].split(':')[0] if flat else '–'} |")
    return lines + [""]


def _pm(mean: float, std: float | None) -> str:
    return f"{mean:.4f}" + ("" if std is None else f" ± {std:.4f}")


def reduced_tables() -> tuple[list[str], list[dict[str, Any]], Path, dict[str, Any]]:
    """The reduced-set table and the per-ID table; also the rows for the figure."""
    path, summary = _summary(REDUCED)
    rows = summary["rows"]
    n_seeds = max(r["n_seeds"] for r in rows)
    lines = ["## Reduced set", "",
             f"BN-folded float checkpoints, 10 full fine-tune epochs (Adam, cosine 1e-4 → 1e-6, "
             f"batch 512), {n_seeds} seeds. Mean ± std across seeds of the per-seed chip mean; "
             "noisy points are evaluated on 5 fixed chips. \"Chip std\": std over the chips, mean "
             "over seeds.", "",
             "| Scheme | Point | Float | Before fine-tune | After fine-tune | Below float | "
             "pAUC after | Val loss after | Chip std | SUSPECT |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        chip = "–" if r["chip_std_after_pp"] is None else f"{r['chip_std_after_pp'] / 100:.4f}"
        lines.append(
            f"| {r['scheme']} | {r['point']} | {r['float_test']:.4f} | "
            f"{_pm(r['test_before_mean'], r['test_before_std'])} | "
            f"{_pm(r['test_after_mean'], r['test_after_std'])} | "
            f"{r['drop_vs_float_after_pp'] / 100:.4f} | "
            f"{_pm(r['test_pauc_after_mean'], r.get('test_pauc_after_std'))} | "
            f"{r['val_loss_after_mean']:.3f} | {chip} | {r['suspect'] or '–'} |")
    before = [r for r in rows if r["suspect_before"]]
    lines += ["", "SUSPECT flags of the evaluation before fine-tuning: "
              + ("none." if not before else "")]
    lines += [f"- {r['scheme']} {r['point']}: {r['suspect_before']}" for r in before]
    lines += ["", "## AUC per machine ID (reduced set, after fine-tune)", "",
              "Mean over seeds and chips. Float: mean over the same seeds.", ""]
    ids = sorted(summary["raw"][0]["test_auc_per_id_after_per_chip"][0])
    seeds = sorted({r["seed"] for r in summary["raw"]})
    floats = {}
    for raw in summary["raw"]:
        if raw["seed"] not in floats:
            config = json.loads(json.dumps(_run_config(RUNS / raw["run_dir"])))
            float_metrics = json.loads(
                (RUNS / config["float_run"] / "metrics.json").read_text())
            floats[raw["seed"]] = {i: float_metrics["test_per_id"][i]["auc"] for i in ids}
    lines += ["| Scheme | Point | " + " | ".join(f"ID {int(i):02d}" for i in ids) + " | Mean |",
              "|---|---|" + "---|" * (len(ids) + 1)]
    float_ids = [_mean([floats[s][i] for s in seeds]) for i in ids]
    lines.append("| – | float | " + " | ".join(f"{v:.4f}" for v in float_ids)
                 + f" | {_mean(float_ids):.4f} |")
    for r in rows:
        group = [x for x in summary["raw"] if (x["scheme"], x["point"]) == (r["scheme"], r["point"])]
        per_id = [_mean([_mean([chip[i] for chip in x["test_auc_per_id_after_per_chip"]])
                         for x in group]) for i in ids]
        lines.append(f"| {r['scheme']} | {r['point']} | " + " | ".join(f"{v:.4f}" for v in per_id)
                     + f" | {_mean(per_id):.4f} |")
    return lines + [""], rows, path, summary


def _run_config(run_dir: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load((run_dir / "config.yaml").read_text())


def plot_sigma(rows: list[dict[str, Any]], path: Path) -> None:
    """AUC after fine-tune vs cell noise for both schemes, with the float line."""
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    n_seeds = max(r["n_seeds"] for r in rows)
    for scheme, line in sorted(effect_lines(rows, "sigma").items()):
        color, marker = SCHEME_STYLE[scheme]
        x = [100 * r["sigma"] for r in line]
        y = [r["test_after_mean"] for r in line]
        err = [r["test_after_std"] or 0.0 for r in line]
        ax.errorbar(x, y, yerr=err, color=color, marker=marker, markersize=6, linewidth=2,
                    capsize=3, elinewidth=1, label=f"Scheme {scheme}")
        ax.annotate(f"Scheme {scheme}", (x[-1], y[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
        ax.set_xticks(x)
    float_auc = _mean([r["float_test"] for r in rows])
    ax.axhline(float_auc, color=MUTED, linestyle="--", linewidth=1,
               label=f"Float ({float_auc:.3f})")
    ax.set_title(f"AE-256S ({n_seeds} seeds)", fontsize=10, color=TEXT, loc="left")
    ax.set_xlabel("Cell noise σ (% of the cell conductance range)", fontsize=8, color=MUTED)
    ax.set_ylabel("Test AUC after fine-tune (mean over machine IDs)", fontsize=8, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.margins(x=0.15)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("AE-256S AUC vs cell noise (b_out 8, b_in 5, b_w 3)", fontsize=11, color=TEXT,
                 x=0.02, ha="left")
    fig.text(0.02, 0.005, "Mean across seeds of the per-seed chip mean; error bars: std across "
             "seeds.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def float_section() -> list[str]:
    """Float baselines of AE-256S."""
    _, summary = _summary_float("ae_256s_float")
    nobn = sorted(RUNS.glob("*_ae_256s_float_nobn_s0_*"))[-1]
    m = json.loads((nobn / "metrics.json").read_text())
    return ["## Float models", "",
            f"- AE-256S with BatchNorm (folded), 3 seeds: AUC {summary['test_auc_mean']:.4f} ± "
            f"{summary['test_auc_std']:.4f}, pAUC {summary['test_pauc_mean']:.4f} ± "
            f"{summary['test_pauc_std']:.4f}. AE-640 float: 0.8405 ± 0.0021.",
            f"- AE-256S without BatchNorm, seed 0: AUC {m['test_auc']:.4f}, pAUC "
            f"{m['test_pauc']:.4f} (`{nobn.name}`).", ""]


def _summary_float(name: str) -> tuple[Path, dict[str, Any]]:
    found = sorted(RUNS.glob(f"*_{name}_summary_*"))
    return found[-1], json.loads((found[-1] / "metrics.json").read_text())


def build(out: Path) -> Path:
    """Write ``findings.md`` and ``ae_sigma.png`` to ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    reduced, rows, reduced_dir, reduced_summary = reduced_tables()
    plot_sigma(rows, out / "ae_sigma.png")
    sources = []
    for sweep in dict.fromkeys([REDUCED, *[v[1] for v in VARIANTS]]):
        path, summary = _summary(sweep)
        commits = ", ".join(c[:7] for c in summary["git_commits"])
        clean = "yes" if summary["all_runs_one_commit_and_clean"] else "no"
        sources.append(f"- `runs/{path.name}`: {len(summary['raw'])} runs, git commit(s) "
                       f"{commits}, one commit and clean tree: {clean}")
    text = ["# Findings: AE-256S", "",
            "Metric: AUC, mean over machine IDs 01–04 (ToyCar dev test set). \"Below float\" is "
            "measured against the variant's own float model. Figure: `ae_sigma.png`.", "",
            *float_section(), *variant_table(), *reduced, COLLAPSE_NOTE, NORMALIZATION, DIAGNOSTIC,
            "## Sources", "", *sources, ""]
    (out / "findings.md").write_text("\n".join(text))
    return out


def main() -> Path:
    """Build the report folder; return its path."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "ae_256s")
    args = parser.parse_args()
    out = build(args.out)
    print(f"report: {out}")
    return out


if __name__ == "__main__":
    main()
