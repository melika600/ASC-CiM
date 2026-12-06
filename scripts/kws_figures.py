"""KWS report figures: accuracy vs cell noise and vs output bits, KWS-FC and KWS-TC, both schemes.

Usage:
    python scripts/kws_figures.py [--kws-fc runs/<kws_fc_full summary>] \
        [--kws-tc runs/<kws_tc_full summary>] [--out reports/figures]

Writes ``kws_sigma.png`` and ``kws_bout.png``. Nothing is trained or evaluated:
the points are the summary rows (``metrics.json``) of the two full sweeps
(KWS-FC, KWS-TC): test accuracy after fine-tuning, mean across seeds of the per-seed
chip mean; error bars are the std across seeds. One panel per model, each with
its own accuracy axis and its float accuracy as a dashed line.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ascim.sweep.report import effect_lines  # noqa: E402
from ascim.utils.provenance import REPO_ROOT  # noqa: E402

KWS_FC = REPO_ROOT / "runs" / "20261123-041116_kws_fc_full_summary_f6d7"
KWS_TC = REPO_ROOT / "runs" / "20261201-205253_kws_tc_full_summary_591e"
SCHEME_STYLE = {"A": ("#257de0", "o"), "B": ("#f47230", "s")}   # color and marker per scheme
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
FIGURES = {   # effect: file, x label, title, legend corner (where the panel has no data)
    "sigma": ("kws_sigma.png", "Cell noise σ (% of the cell conductance range)",
              "KWS accuracy vs cell noise (b_out 8, b_in 5, b_w 3)", "lower left"),
    "b_out": ("kws_bout.png", "Output bits b_out (every layer)",
              "KWS accuracy vs output precision (σ 0, b_in 5, b_w 3)", "lower right"),
}


def _rows(summary_dir: Path) -> tuple[list[dict[str, Any]], int]:
    """Summary rows and the number of seeds of a full-sweep summary run."""
    metrics = json.loads((summary_dir / "metrics.json").read_text())
    return metrics["rows"], max(row["n_seeds"] for row in metrics["rows"])


def _panel(ax: plt.Axes, rows: list[dict[str, Any]], effect: str, title: str) -> None:
    """Accuracy after fine-tuning vs ``effect`` for both schemes, with the float line."""
    scale = 100.0 if effect == "sigma" else 1.0
    lines = effect_lines(rows, effect)
    values = [100 * row["test_after_mean"] for line in lines.values() for row in line]
    ends = [100 * line[-1]["test_after_mean"] for line in lines.values()]
    # end labels of lines that finish close together are moved apart (above / below)
    close = len(ends) == 2 and abs(ends[0] - ends[1]) < 0.06 * (max(values) - min(values))
    for scheme, line in sorted(lines.items()):
        color, marker = SCHEME_STYLE[scheme]
        x = [scale * row[effect] for row in line]
        y = [100 * row["test_after_mean"] for row in line]
        err = [100 * (row["test_after_std"] or 0.0) for row in line]
        ax.errorbar(x, y, yerr=err, color=color, marker=marker, markersize=6, linewidth=2,
                    capsize=3, elinewidth=1, label=f"Scheme {scheme}")
        above = y[-1] >= max(ends)
        shift = (5 if above else -5) if close else 0
        ax.annotate(f"Scheme {scheme}", (x[-1], y[-1]), xytext=(6, shift),
                    textcoords="offset points", fontsize=8, color=TEXT,
                    va="center" if not close else ("bottom" if above else "top"))
        ax.set_xticks(x)
    float_accuracy = 100 * sum(row["float_test"] for row in rows) / len(rows)
    ax.axhline(float_accuracy, color=MUTED, linestyle="--", linewidth=1,
               label=f"Float ({float_accuracy:.1f} %)")
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.margins(x=0.12)


def make_figures(kws_fc: Path, kws_tc: Path, out: Path) -> list[Path]:
    """Write the two figures to ``out``; return their paths."""
    out.mkdir(parents=True, exist_ok=True)
    models = [("KWS-FC", *_rows(kws_fc)), ("KWS-TC", *_rows(kws_tc))]
    written = []
    for effect, (name, xlabel, title, corner) in FIGURES.items():
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
        for ax, (label, rows, seeds) in zip(axes, models, strict=True):
            _panel(ax, rows, effect, f"{label} ({seeds} seeds)")
            ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
        axes[0].set_ylabel("Test accuracy after fine-tune (%)", fontsize=8, color=MUTED)
        axes[0].legend(fontsize=8, frameon=False, loc=corner)
        fig.suptitle(title, fontsize=11, color=TEXT, x=0.01, ha="left")
        fig.text(0.01, 0.005, "Mean across seeds of the per-seed chip mean; error bars: std "
                 "across seeds. Each panel has its own accuracy axis.", fontsize=7, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        path = out / name
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(path)
    return written


def main() -> list[Path]:
    """Build the figures; return their paths."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kws-fc", type=Path, default=KWS_FC, help="KWS-FC full-sweep summary run")
    parser.add_argument("--kws-tc", type=Path, default=KWS_TC, help="KWS-TC full-sweep summary run")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "figures")
    args = parser.parse_args()
    paths = make_figures(args.kws_fc, args.kws_tc, args.out)
    for path in paths:
        print(f"figure: {path}")
    return paths


if __name__ == "__main__":
    main()
