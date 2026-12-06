"""Plots and the findings file of a one-effect-at-a-time sweep.

Inputs are the summary rows of :func:`ascim.sweep.runner.summarize`. The
findings file states numbers only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EFFECT_ORDER = ("b_out", "b_in", "b_w", "sigma")
EFFECT_LABEL = {"b_out": "output bits b_out", "b_in": "input bits b_in",
                "b_w": "bits per cell b_w", "sigma": "cell noise σ (% of cell range)"}
LOWER_IS_HARDER = {"b_out": True, "b_in": True, "b_w": True, "sigma": False}
# Sweep metric of a workload. Both are shown × 100, so "pp" is 0.01 of the metric.
METRIC_NAME = {"accuracy": "accuracy", "auc": "AUC"}
METRIC_UNIT = {"accuracy": "Test accuracy in %",
               "auc": "Test AUC × 100 (mean over machine IDs; 1 pp = 0.01 AUC)"}


def effect_lines(rows: list[dict[str, Any]], effect: str) -> dict[str, list[dict[str, Any]]]:
    """Per scheme, the rows along ``effect`` (the default point included), sorted by value."""
    lines: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["effect"] in (effect, None):
            lines.setdefault(row["scheme"], []).append(row)
    for scheme in lines:
        lines[scheme].sort(key=lambda r: r[effect])
    return {s: line for s, line in lines.items() if len(line) > 1}


def swept_effects(rows: list[dict[str, Any]]) -> list[str]:
    """Effects that have at least one non-default point, in the standard order."""
    present = {r["effect"] for r in rows}
    return [e for e in EFFECT_ORDER if e in present]


def within_tolerance(line: list[dict[str, Any]], effect: str, tolerance: float) -> Any:
    """The hardest setting that is still within ``tolerance`` of the default point.

    "Within" means: after-fine-tune mean >= default mean − tolerance. The
    result is the smallest value (largest for σ) such that it and every
    easier swept value are within the tolerance; ``None`` if not even the
    setting next to the default is.
    """
    default = next(r for r in line if r["effect"] is None)
    limit = default["test_after_mean"] - tolerance
    ordered = sorted(line, key=lambda r: r[effect], reverse=LOWER_IS_HARDER[effect])
    start = ordered.index(default)
    result = default[effect]
    for row in ordered[start + 1:]:          # towards harder settings
        if row["test_after_mean"] < limit:
            break
        result = row[effect]
    return result


def plot_effect(rows: list[dict[str, Any]], effect: str, path: Path, title: str = "",
                tolerance: float | None = None, metric: str = "accuracy") -> None:
    """Accuracy vs one effect for every scheme: before (dashed) and after (solid) fine-tuning.

    Error bars: std across seeds. Shaded band: ± chip-to-chip std around the
    after-fine-tune mean. Dotted line: float. With ``tolerance``, one
    dash-dot line per scheme at its default-point mean − tolerance.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = 100.0 if effect == "sigma" else 1.0
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for scheme, line in effect_lines(rows, effect).items():
        x = [scale * r[effect] for r in line]
        after = [100 * r["test_after_mean"] for r in line]
        before = [100 * r["test_before_mean"] for r in line]
        after_std = [100 * (r["test_after_std"] or 0.0) for r in line]
        before_std = [100 * (r["test_before_std"] or 0.0) for r in line]
        chip = [r["chip_std_after_pp"] or 0.0 for r in line]
        solid = ax.errorbar(x, after, yerr=after_std, marker="o", capsize=3,
                            label=f"Scheme {scheme}, after fine-tune")
        color = solid.lines[0].get_color()
        ax.errorbar(x, before, yerr=before_std, marker="s", capsize=3, linestyle="--",
                    color=color, alpha=0.7, label=f"Scheme {scheme}, before fine-tune")
        ax.fill_between(x, [a - c for a, c in zip(after, chip, strict=True)],
                        [a + c for a, c in zip(after, chip, strict=True)], color=color, alpha=0.15)
        ax.set_xticks(x)
        default = next((r for r in line if r["effect"] is None), None)
        if tolerance is not None and default is not None:
            ax.axhline(100 * (default["test_after_mean"] - tolerance), color=color, linestyle="-.",
                       linewidth=0.9, alpha=0.8,
                       label=f"Scheme {scheme}, default − {100 * tolerance:g} pp")
    floats = [r["float_test"] for r in rows]
    float_mean = 100 * sum(floats) / len(floats)
    percent = " %" if metric == "accuracy" else ""
    ax.axhline(float_mean, color="gray", linestyle=":", label=f"float ({float_mean:.2f}{percent})")
    ax.set_xlabel(EFFECT_LABEL[effect])
    ax.set_ylabel("test accuracy (%)" if metric == "accuracy" else "test AUC × 100")
    ax.set_title(title or f"{METRIC_NAME[metric].capitalize()} vs {effect}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _pm(mean: float, std: float | None) -> str:
    return f"{100 * mean:.2f}" + ("" if std is None else f" ± {100 * std:.2f}")


def _show(effect: str, value: Any) -> str:
    return f"{100 * value:g} %" if effect == "sigma" else f"{value}"


def _within_note(line: list[dict[str, Any]], effect: str, tolerance: float) -> str:
    """The within-tolerance setting of one scheme, with its gap compared to 2× the seed std there."""
    value = within_tolerance(line, effect, tolerance)
    default = next(r for r in line if r["effect"] is None)
    row = next(r for r in line if r[effect] == value)
    if row is default:
        return f"{_show(effect, value)} (the default point itself)"
    gap = 100 * (default["test_after_mean"] - row["test_after_mean"])
    if row["test_after_std"] is None:
        return f"{_show(effect, value)} (gap {gap:.2f} pp; one seed, no seed std)"
    twice = 200 * row["test_after_std"]
    verdict = "larger" if gap > twice else "not larger"
    return (f"{_show(effect, value)} (gap to default {gap:.2f} pp, 2× seed std {twice:.2f} pp: "
            f"gap {verdict} than 2× seed std)")


def _ablation_section(rows: list[dict[str, Any]], defaults: dict[str, dict[str, Any]],
                      metric: str = "accuracy") -> list[str]:
    """Table of the scaling-rule ablation: one line per (point, scheme), one column pair per variant."""
    variants: list[tuple[str, str]] = []
    groups: dict[tuple[str, str], dict[tuple[str, str], dict[str, Any]]] = {}
    for r in rows:
        variant = (r["clip_mode"], r["weight_range"])
        if variant not in variants:
            variants.append(variant)
        reference = defaults.get(r["scheme"], r)
        changed = [f"{e} {_show(e, r[e])}" for e in EFFECT_ORDER if r[e] != reference[e]]
        groups.setdefault((", ".join(changed) or "default", r["scheme"]), {})[variant] = r
    floats = sorted({round(100 * r["float_test"], 2) for r in rows})
    seeds = sorted({r["n_seeds"] for r in rows})
    lines = ["## Ablation: clip rule and weight scale", "",
             f"Variants are (clip mode, weight range). {'/'.join(map(str, seeds))} seed(s), float "
             f"{'/'.join(f'{f:.2f}' for f in floats)}. {METRIC_UNIT[metric]}, before / after "
             "fine-tune. The other effects are at the default point.", "",
             "| Point | Scheme | " + " | ".join(
                 f"({c}, {w}) before | ({c}, {w}) after" for c, w in variants) + " |",
             "|---|---|" + "---|---|" * len(variants)]
    for (point, scheme), by_variant in groups.items():
        cells = []
        for variant in variants:
            r = by_variant.get(variant)
            if r is None:
                cells += ["–", "–"]
                continue
            cells += [_pm(r["test_before_mean"], r["test_before_std"])
                      + (" (SUSPECT)" if r["suspect_before"] else ""),
                      _pm(r["test_after_mean"], r["test_after_std"])
                      + (" (SUSPECT)" if r["suspect"] else "")]
        lines.append(f"| {point} | {scheme} | " + " | ".join(cells) + " |")
    return lines + [""]


def _suspect_lines(rows: list[dict[str, Any]], prefix: str = "") -> list[str]:
    lines = []
    for r in rows:
        for key, when in (("suspect_before", "before"), ("suspect", "after")):
            if r[key]:
                lines.append(f"- {prefix}Scheme {r['scheme']}, {r['point']}, {when} fine-tune: "
                             f"{r[key].removeprefix('SUSPECT: ')}")
    return lines


def comparison_section(entries: list[dict[str, Any]], tolerance: float) -> list[str]:
    """Table of several models side by side, one line per (model, scheme).

    Each entry: ``{"label", "rows" (summary rows of its one-at-a-time sweep),
    "tiles": {scheme: tiles}, "passes": passes per inference}``. Columns:
    float accuracy, default point after fine-tune and its drop below float,
    and per effect the hardest setting within ``tolerance`` of that model's
    default point (:func:`within_tolerance`).
    """
    effects = [e for e in EFFECT_ORDER if all(e in swept_effects(x["rows"]) for x in entries)]
    header = ["Model", "Scheme", "Float", "Default point, after", "Drop below float (pp)",
              *[f"{'Smallest' if LOWER_IS_HARDER[e] else 'Largest'} {e} within "
                f"{100 * tolerance:g} pp" for e in effects], "Tiles", "Passes per inference"]
    lines = ["## " + " vs ".join(x["label"] for x in entries), "",
             f"Within {100 * tolerance:g} pp of each model's own default point, after fine-tune "
             "(same rule as above). Tiles at the project tile size; passes per inference from "
             "`configs/workloads.yaml`.", "",
             "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for entry in entries:
        rows = entry["rows"]
        for scheme in sorted({r["scheme"] for r in rows}):
            default = next(r for r in rows if r["scheme"] == scheme and r["effect"] is None)
            cells = [entry["label"], scheme, f"{100 * default['float_test']:.2f}",
                     _pm(default["test_after_mean"], default["test_after_std"]),
                     f"{default['drop_vs_float_after_pp']:.2f}"]
            for effect in effects:
                line = effect_lines(rows, effect)[scheme]
                cells.append(_show(effect, within_tolerance(line, effect, tolerance)))
            cells += [str(entry["tiles"][scheme]), str(entry["passes"])]
            lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def render_findings(name: str, rows: list[dict[str, Any]], tolerance: float,
                    n_seeds: int, finetune_epochs: int,
                    ablation_rows: list[dict[str, Any]] | None = None,
                    model_label: str | None = None,
                    comparison: list[dict[str, Any]] | None = None,
                    notes: list[str] | None = None, metric: str = "accuracy") -> str:
    """Findings as markdown: numbers only.

    ``ablation_rows`` (summary rows of a scaling-rule ablation sweep) add a
    table; ``model_label`` adds the precision-chain line under ``b_out``;
    ``comparison`` (entries of :func:`comparison_section`) adds the
    model-vs-model table; ``notes`` are stated after the default points.
    """
    schemes = sorted({r["scheme"] for r in rows})
    defaults = {r["scheme"]: r for r in rows if r["effect"] is None}
    floats = [r["float_test"] for r in rows]
    lines = [
        f"# Findings: sweep `{name}`", "",
        f"{METRIC_UNIT[metric]}, {n_seeds} seed(s), {finetune_epochs} fine-tune epoch(s). Mean ± std "
        "across seeds of the per-seed chip mean. \"Before\" = no fine-tuning. One effect varies; "
        "the others are at the default point.", "",
        f"- Float: {100 * sum(floats) / len(floats):.2f}",
    ]
    for s in schemes:
        d = defaults[s]
        lines.append(
            f"- Default point (b_out {d['b_out']}, b_in {d['b_in']}, b_w {d['b_w']}, σ "
            f"{_show('sigma', d['sigma'])}), Scheme {s}: before {_pm(d['test_before_mean'], d['test_before_std'])}, "
            f"after {_pm(d['test_after_mean'], d['test_after_std'])} "
            f"({d['drop_vs_float_after_pp']:.2f} pp below float)")
    lines += [f"- {note}" for note in notes or []]
    lines += ["", f"\"Within {100 * tolerance:g} pp\": after-fine-tune mean >= the scheme's default-point "
              f"mean − {100 * tolerance:g} pp, for that setting and every easier swept setting.", ""]
    for effect in swept_effects(rows):
        by_scheme = effect_lines(rows, effect)
        values = sorted({r[effect] for line in by_scheme.values() for r in line})
        lines += [f"## {effect}", "",
                  "| " + effect + " | " + " | ".join(
                      f"{s} before | {s} after | {s} chip std (pp) | {s} − default (pp)"
                      for s in schemes) + (" | A − B after (pp) |" if schemes == ["A", "B"] else " |"),
                  "|---|" + "---|---|---|---|" * len(schemes)
                  + ("---|" if schemes == ["A", "B"] else "")]
        gaps = []
        for value in values:
            cells, means = [], {}
            for s in schemes:
                row = next((r for r in by_scheme.get(s, []) if r[effect] == value), None)
                if row is None:
                    cells += ["–"] * 4
                    continue
                means[s] = row["test_after_mean"]
                chip = "–" if row["chip_std_after_pp"] is None else f"{row['chip_std_after_pp']:.2f}"
                cells += [_pm(row["test_before_mean"], row["test_before_std"]),
                          _pm(row["test_after_mean"], row["test_after_std"]), chip,
                          f"{100 * (row['test_after_mean'] - defaults[s]['test_after_mean']):+.2f}"]
            line = f"| {_show(effect, value)} | " + " | ".join(cells) + " |"
            if schemes == ["A", "B"] and len(means) == 2:
                gap = 100 * (means["A"] - means["B"])
                gaps.append((value, gap))
                line += f" {gap:+.2f} |"
            lines.append(line)
        lines.append("")
        word = "Smallest" if LOWER_IS_HARDER[effect] else "Largest"
        lines.append(f"- {word} {effect} within {100 * tolerance:g} pp of the default point: " + "; ".join(
            f"Scheme {s}: {_within_note(by_scheme[s], effect, tolerance)}"
            for s in schemes if s in by_scheme))
        if effect == "b_out" and model_label:
            need = " / ".join(f"{within_tolerance(by_scheme[s], effect, tolerance)} ({s})"
                              for s in schemes if s in by_scheme)
            lines.append(f"- Precision chain: b_out ≥ {need} within {100 * tolerance:g} pp → "
                         f"required readout ENOB for {model_label}")
        if gaps:
            low, high = min(gaps, key=lambda g: g[1]), max(gaps, key=lambda g: g[1])
            lines.append(f"- A − B after fine-tune: from {low[1]:+.2f} pp (at {_show(effect, low[0])}) "
                         f"to {high[1]:+.2f} pp (at {_show(effect, high[0])})")
        lines.append("")
    if ablation_rows:
        lines += _ablation_section(ablation_rows, defaults, metric)
    if comparison:
        lines += comparison_section(comparison, tolerance)
    lines += ["## SUSPECT rows", ""]
    flagged = _suspect_lines(rows) + _suspect_lines(ablation_rows or [], "Ablation, ")
    lines += flagged or ["- none"]
    return "\n".join(lines) + "\n"
