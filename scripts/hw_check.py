"""Sanity check of the L1 hardware layers on a real float checkpoint.

Usage:
    python scripts/hw_check.py --float-run runs/<float seed run>

Loads the run's folded checkpoint (SHA-256 verified), applies the hardware
effects WITHOUT fine-tuning and reports test accuracy for Scheme A and B.
Not a sweep. Writes ``metrics.json`` and ``report.md``.

The model is prepared by ``ascim.sweep.runner.calibrated_model``, the same
code path as the sweep runner (seeding, clip calibration pass), so the numbers
equal the sweep's "before fine-tune" column for the same point and seed.

- Tolerance check, conversions only (default b_out and b_in; b_w and σ off):
  \\|Δ test accuracy\\| vs the float model must be <= ``--tolerance-pp``
  (0.5 pp). The max relative logit error (max \\|hw − float\\| / max \\|float\\|)
  is reported next to it.
- No-retraining robustness (reported, no pass/fail): the
  ``configs/hardware.yaml`` defaults (adds b_w) and the defaults with cell
  noise (``--sigma``, N_chip fixed instances).
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics
from pathlib import Path
from typing import Any

import torch
import yaml

from ascim.data.kws_cache import open_cache
from ascim.data.kws_config import KWS_CONFIG_PATH, load_kws_config
from ascim.hw.effects import HwEffects
from ascim.sweep.runner import _Parts, calibrated_model
from ascim.models.mlp import build_mlp
from ascim.models.workload import host_wrap
from ascim.train.loop import predict, resolve_device
from ascim.train.metrics import accuracy
from ascim.utils.checkpoint import load_run_checkpoint
from ascim.utils.config import load_hardware, load_models, load_workloads
from ascim.utils.logging import get_logger
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, create_run_dir, gpu_status, write_metrics


def main() -> Path:
    """Run the check and write a run directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--float-run", type=Path, required=True)
    parser.add_argument("--sigma", type=float, default=0.10)
    parser.add_argument("--tolerance-pp", type=float, default=0.5)
    parser.add_argument("--ablation", action="store_true",
                        help="also evaluate each default effect alone (diagnosis, sigma = 0)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kws-config", type=Path, default=KWS_CONFIG_PATH)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()

    hw = load_hardware()
    checkpoint = load_run_checkpoint(args.float_run)
    float_config = yaml.safe_load((args.float_run / "config.yaml").read_text())
    spec = load_models(hw)[float_config["train"]["model"]]
    cache = open_cache(load_kws_config(args.kws_config))
    if cache is None or cache.key != float_config["cache_key"]:
        raise RuntimeError("configs/kws.yaml no longer gives the feature cache of the float run "
                           f"({float_config['cache_key'][:16]})")
    input_clip = cache.input_clip(hw.hw_effects.input_clip.percentile)
    device = resolve_device(args.device)
    seed = int(float_config["seed"])

    defaults = HwEffects.from_defaults(hw)
    conversions = "conversions_only"
    points = {conversions: dataclasses.replace(defaults, b_w=None, sigma=None),
              "defaults": defaults,
              f"defaults_sigma_{args.sigma:g}": dataclasses.replace(defaults, sigma=args.sigma)}
    kinds = {name: "tolerance check" if name == conversions else "no-retraining robustness"
             for name in points}
    if args.ablation:
        points.update({
            "only_b_out": HwEffects(b_out=defaults.b_out),
            "only_b_in": HwEffects(b_in=defaults.b_in, input_clip_mode=defaults.input_clip_mode),
            "only_b_w": dataclasses.replace(defaults, b_out=None, b_in=None, sigma=None),
        })
    chip_seeds = list(hw.hw_effects.eval_noise_seeds())
    config = {
        "task": "hw_check", "float_run": args.float_run.name,
        "checkpoint": checkpoint.provenance(), "cache_key": cache.key, "seed": seed,
        "points": {k: dataclasses.asdict(v) for k, v in points.items()},
        "chip_seeds": chip_seeds, "input_clip": input_clip, "fine_tuning": "none",
        "tolerance_pp": args.tolerance_pp,
        "hw_effects_config": hw.hw_effects.to_dict(),
        "device": dataclasses.asdict(hw.device),
    }
    run_dir = create_run_dir("hw_check", config, seed, runs_root=args.runs_root,
                             env_extra={"device": str(device), "gpu_status_at_start": gpu_status()})
    log = get_logger(run_dir).info

    parts = _Parts(cache, device)
    x, y = parts.get("test")
    core = build_mlp(spec)
    core.load_state_dict(checkpoint.state)
    reference = host_wrap(core, load_workloads().get(spec.name))    # host windows / average
    float_logits = predict(reference.to(device), x)
    float_accuracy = accuracy(float_logits, y)
    log(f"float test accuracy {float_accuracy:.4f} (run recorded "
        f"{checkpoint.run_metrics['test_accuracy']:.4f})")
    weights = {}
    for i, key in enumerate(sorted(k for k in checkpoint.state if k.endswith("weight"))):
        w = checkpoint.state[key]
        w_absmax = float(w.abs().max())
        weights[f"L{i + 1}"] = {
            "w_absmax": w_absmax, "std": float(w.std()),
            "std_over_w_absmax": float(w.std()) / w_absmax,
            # weights that round to the zero level at the default b_w
            "fraction_zero_A": float((w.abs() < 0.5 * w_absmax / (2 ** defaults.b_w - 1))
                                     .float().mean()),
            "fraction_zero_B": float((w.abs() < 0.5 * 2 * w_absmax / (2 ** defaults.b_w - 2))
                                     .float().mean()),
        }
        log(f"float weights L{i + 1}: {weights[f'L{i + 1}']}")
    results: dict[str, Any] = {}
    for name, effects in points.items():
        for scheme in ("A", "B"):
            model, _, info = calibrated_model(checkpoint, spec, hw, scheme, effects, cache, parts,
                                              seed, device)
            chips = chip_seeds if effects.noisy else [None]
            per_chip, layers = [], []
            for chip in chips:
                model.set_chip(chip)
                logits = predict(model, x)
                per_chip.append({
                    "chip_seed": chip, "test_accuracy": accuracy(logits, y),
                    "max_relative_logit_error": float(
                        (logits - float_logits).abs().max() / float_logits.abs().max()),
                    "relative_rms_logit_error": float(
                        (logits - float_logits).pow(2).mean().sqrt()
                        / float_logits.pow(2).mean().sqrt()),
                    "prediction_agreement_with_float": float(
                        (logits.argmax(1) == float_logits.argmax(1)).float().mean()),
                })
                layers.append(model.summary())   # statistics of the last evaluation batch
            values = [c["test_accuracy"] for c in per_chip]
            mean = statistics.mean(values)
            entry = {
                "scheme": scheme, "effects": effects.to_dict(),
                "kind": kinds.get(name, "ablation"),
                "test_accuracy": mean, "delta_pp_vs_float": 100 * (mean - float_accuracy),
                "chip_std": statistics.stdev(values) if len(values) > 1 else None,
                "per_chip": per_chip, "layers_per_chip": layers,
                "clip_start": info["clip_start"],
                "clip_float_statistic": info["clip_float_statistic"],
                "calibration": info["calibration"],
            }
            results[f"{name}/{scheme}"] = entry
            log(f"{name} scheme {scheme}: test {mean:.4f} ({entry['delta_pp_vs_float']:+.2f} pp vs "
                f"float), chips {['%.4f' % v for v in values]}, max rel logit error "
                f"{max(c['max_relative_logit_error'] for c in per_chip):.3f}")
            for s in layers[0]:
                log(f"   {s['layer']}: tiles {s['row_tiles']}x{s['col_tiles']}, w_absmax "
                    f"{s['w_absmax']:.4f}, cell levels {s['cell_levels']}, signed levels "
                    f"{s['signed_weight_levels']}, scale/max {s['w_scale_over_max']:.3f}, "
                    f"clip {s['clip']}, at clip "
                    f"{s['fraction_at_clip']}, clamped {s['clamped_fraction']}")
    tolerance = {
        scheme: {"point": conversions,
                 "delta_pp": results[f"{conversions}/{scheme}"]["delta_pp_vs_float"],
                 "within_tolerance": abs(results[f"{conversions}/{scheme}"]["delta_pp_vs_float"])
                 <= args.tolerance_pp} for scheme in ("A", "B")}
    log(f"tolerance check (|delta| <= {args.tolerance_pp} pp, conversions only): {tolerance}")

    lines = ["# Hardware-layer check without fine-tuning", "",
             f"Float run `{args.float_run.name}` (seed {seed}), checkpoint SHA-256 "
             f"`{checkpoint.sha256}`. Float test accuracy {100 * float_accuracy:.2f} %.",
             f"Cell: G = G_min + level·ΔG, G_max/G_min = {hw.device.g_on_off_ratio:g}; noisy cells "
             "are clamped at G = 0.", "",
             "| Point | Kind | Scheme | Test accuracy | Δ vs float (pp) | Chip std (pp) | "
             "Max rel. logit error | Clamped cells (max over layers) |",
             "|---|---|---|---|---|---|---|---|"]
    for key, r in results.items():
        clamped = max((s["clamped_fraction"].get("all", 0.0)
                       for chip in r["layers_per_chip"] for s in chip), default=0.0)
        chip_std = "–" if r["chip_std"] is None else f"{100 * r['chip_std']:.2f}"
        lines.append(
            f"| {key.split('/')[0]} | {r['kind']} | {r['scheme']} | {100 * r['test_accuracy']:.2f} % "
            f"| {r['delta_pp_vs_float']:+.2f} | {chip_std} | "
            f"{max(c['max_relative_logit_error'] for c in r['per_chip']):.3f} | {clamped:.4f} |")
    lines += ["", f"Tolerance (conversions only, |Δ| <= {args.tolerance_pp} pp): " + ", ".join(
        f"Scheme {s}: {v['delta_pp']:+.2f} pp, {'PASS' if v['within_tolerance'] else 'FAIL'}"
        for s, v in tolerance.items()),
        "", "b_w and σ results are no-retraining robustness numbers (no fine-tuning), not a "
        "pass/fail check.", "", "## Layers at the defaults", "",
        "| Scheme | Layer | Tiles (r×c) | w_absmax | w_max_cell | Cell levels | "
        "Signed weight levels | Output levels | Calibrated clip |",
        "|---|---|---|---|---|---|---|---|---|"]
    for scheme in ("A", "B"):
        for s in results[f"defaults/{scheme}"]["layers_per_chip"][0]:
            lines.append(
                f"| {scheme} | {s['layer']} | {s['row_tiles']}×{s['col_tiles']} | {s['w_absmax']:.4f} "
                f"| {s['w_max_cell']:.4f} | {s['cell_levels']} | {s['signed_weight_levels']} | "
                f"{s['output_levels']} | {s['clip']:.3f} |")
    lines += ["", "Signed weight levels: Scheme A 2·2^b_w − 1 (G+ and G− each 2^b_w levels on "
              "[0, w_absmax]); Scheme B 2^b_w − 1 (no zero level at b_w = 1). w_absmax is per layer.", ""]
    (run_dir / "report.md").write_text("\n".join(lines))
    write_metrics(run_dir, {"float_test_accuracy": float_accuracy, "results": results,
                            "float_weights": weights,
                            "tolerance_check": tolerance, "checkpoint": checkpoint.provenance()})
    return run_dir


if __name__ == "__main__":
    main()
