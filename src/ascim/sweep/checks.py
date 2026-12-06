"""SUSPECT rules of docs/spec.md §5 rule 4, plus the runaway-clip rule (thresholds in
``configs/run_rules.yaml``).

A flag marks a result as likely model collapse or a clip bug. Nothing is
stopped or marked ``_INVALID`` automatically: the user reviews flagged runs.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from ascim.utils.config import CONFIG_DIR, ConfigError

RUN_RULES_PATH = CONFIG_DIR / "run_rules.yaml"
BIT_EFFECTS = ("b_out", "b_in")


@dataclass(frozen=True)
class SuspectRules:
    """Thresholds of the three SUSPECT rules."""

    metric_drop_min: float
    metric_drop_seed_std_factor: float
    min_output_std_over_clip: float
    max_fraction_at_clip: float
    max_clip_ratio: float


@dataclass(frozen=True)
class AdSuspectRules:
    """Thresholds of the SUSPECT rule for autoencoder (anomaly-detection) runs.

    Rule (e), flat loss: with inputs normalized to unit variance, an
    autoencoder whose output collapsed to a constant has an MSE training loss
    of 1.0 (the input variance). The rule fires when the loss stays within
    ``flat_loss_tolerance`` of 1.0 for ``flat_loss_min_epochs`` consecutive
    epochs.
    """

    flat_loss_tolerance: float
    flat_loss_min_epochs: int


def _load_rules(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text())
    names = {f.name for f in fields(SuspectRules)}
    ad_names = {f.name for f in fields(AdSuspectRules)}
    if (not isinstance(raw, dict) or set(raw) != {"suspect", "suspect_ad"}
            or set(raw["suspect"]) != names or set(raw["suspect_ad"]) != ad_names):
        raise ConfigError(f"{path.name}: expected 'suspect' with exactly the keys {sorted(names)} "
                          f"and 'suspect_ad' with exactly the keys {sorted(ad_names)}")
    return raw


def load_ad_run_rules(path: Path | str = RUN_RULES_PATH) -> AdSuspectRules:
    """Load the ``suspect_ad`` section of ``configs/run_rules.yaml``."""
    path = Path(path)
    raw = _load_rules(path)["suspect_ad"]
    tolerance, epochs = raw["flat_loss_tolerance"], raw["flat_loss_min_epochs"]
    if (isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1
            or isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or tolerance <= 0):
        raise ConfigError(f"{path.name}: suspect_ad needs flat_loss_tolerance > 0 and an integer "
                          "flat_loss_min_epochs >= 1")
    return AdSuspectRules(float(tolerance), epochs)


def flat_loss_flags(history: list[dict[str, Any]], rules: AdSuspectRules,
                    normalized: bool = True) -> list[str]:
    """Rule (e): the training loss is flat at the input variance (collapsed autoencoder).

    ``history``: one entry per epoch with ``train_loss`` (MSE against the
    input). ``normalized``: the inputs have unit variance; without
    normalization the rule does not apply and nothing is flagged.
    """
    if not normalized:
        return []
    longest = run = 0
    for entry in history:
        run = run + 1 if abs(entry["train_loss"] - 1.0) < rules.flat_loss_tolerance else 0
        longest = max(longest, run)
    if longest >= rules.flat_loss_min_epochs:
        return [f"training loss flat at the input variance (|loss - 1| < "
                f"{rules.flat_loss_tolerance:g}) for {longest} consecutive epochs: the output "
                "collapsed to a constant"]
    return []


def load_run_rules(path: Path | str = RUN_RULES_PATH) -> SuspectRules:
    """Load the ``suspect`` section of ``configs/run_rules.yaml``."""
    path = Path(path)
    raw = _load_rules(path)
    names = {f.name for f in fields(SuspectRules)}
    values = {k: float(v) for k, v in raw["suspect"].items()}
    if any(v < 0 for v in values.values()):
        raise ConfigError(f"{path.name}: thresholds must be >= 0")
    return SuspectRules(**values)


def layer_flags(layers_per_chip: list[list[dict[str, Any]]], rules: SuspectRules) -> list[str]:
    """Rules (b) and (c) on per-layer statistics (one list of layers per chip instance)."""
    flags: list[str] = []
    for layers in layers_per_chip:
        for s in layers:
            if s.get("clip") is None or s.get("output_std") is None:
                continue                                   # layer without an output quantizer
            if s["output_std"] < rules.min_output_std_over_clip * s["clip"]:
                flag = (f"{s['layer']}: output std < "
                        f"{rules.min_output_std_over_clip:g} x clip")
                if flag not in flags:
                    flags.append(flag)
            if s["fraction_at_clip"] > rules.max_fraction_at_clip:
                flag = (f"{s['layer']}: more than {100 * rules.max_fraction_at_clip:g} % "
                        "of values at the clip limits")
                if flag not in flags:
                    flags.append(flag)
    return flags


def clip_flags(clips: list[dict[str, Any]], rules: SuspectRules) -> list[str]:
    """Rule (d), runaway clip: a layer's end / start clip ratio above the limit.

    ``clips`` holds per layer ``start`` (calibrated, before fine-tuning) and
    ``end`` (after fine-tuning); layers without a clip are skipped.
    """
    flags = []
    for c in clips:
        if c.get("start") and c.get("end") is not None:
            ratio = c["end"] / c["start"]
            if ratio > rules.max_clip_ratio:
                flags.append(f"{c['layer']}: clip grew {ratio:.1f}x during fine-tuning "
                             f"(limit {rules.max_clip_ratio:g}x)")
    return flags


def monotonic_flags(points: list[dict[str, Any]], rules: SuspectRules) -> dict[int, list[str]]:
    """Rule (a): the metric drops when b_out or b_in increases.

    ``points`` are rows of ONE scheme with ``effects`` (all effect values),
    ``metric_mean`` and ``metric_std`` (across seeds; ``None`` with one seed).
    Two points are compared only if they differ in that one effect and
    nothing else.
    Returns ``{index into points: [flags]}`` for the higher-precision point of
    every offending pair of neighbouring values.
    """
    flags: dict[int, list[str]] = {}
    for effect in BIT_EFFECTS:
        # only points that differ in this effect alone are comparable
        lines: dict[tuple, list[int]] = {}
        for i, p in enumerate(points):
            if p["effects"].get(effect) is None:
                continue
            others = tuple(sorted((k, str(v)) for k, v in p["effects"].items() if k != effect))
            lines.setdefault(others, []).append(i)
        pairs = []
        for line in lines.values():
            line.sort(key=lambda i: points[i]["effects"][effect])
            pairs += [(lo, hi) for lo, hi in zip(line, line[1:], strict=False)
                      if points[hi]["effects"][effect] > points[lo]["effects"][effect]]
        for low, high in pairs:
            a, b = points[low], points[high]
            seed_std = max(a.get("metric_std") or 0.0, b.get("metric_std") or 0.0)
            limit = max(rules.metric_drop_min, rules.metric_drop_seed_std_factor * seed_std)
            drop = a["metric_mean"] - b["metric_mean"]
            if drop > limit:
                flags.setdefault(high, []).append(
                    f"metric drops by {100 * drop:.2f} pp when {effect} increases from "
                    f"{a['effects'][effect]} to {b['effects'][effect]}")
    return flags
