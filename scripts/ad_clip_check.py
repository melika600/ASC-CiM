"""Final-layer output clipping check for the AD autoencoder.

Usage:
    python scripts/ad_clip_check.py --float-run runs/<ae_640_float seed run>

For KWS the final-layer output quantizer does not change the argmax, but the
AD metric is the reconstruction error, so clipping the reconstruction changes
the anomaly score. This check loads the run's folded checkpoint (SHA-256
verified) and evaluates the hardware model WITHOUT fine-tuning, with the
conversions only (b_w and cell noise off), for three settings of the final
layer: quantizer off, on with the default clip (``hw_effects.clip.mode``) and
on with the percentile clip (``ema_percentile``, ``clip.percentile``).

Standalone path (independent of the AD path of the sweep runner). The
model is built and calibrated as in the sweep runner (``set_seed``,
``hw_model_from_run``, ``calibrate_clips`` with ``clip.calibration_batches``
random training batches). Writes ``metrics.json``, ``summary_clip_check.csv``
and ``summary_clip_check.md``. Not a sweep: one seed, no pass/fail beyond the table.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
from pathlib import Path
from typing import Any

import torch
import yaml

from ascim.data.ad_cache import open_cache
from ascim.data.ad_config import ad_config_from_dict
from ascim.hw.effects import HwEffects
from ascim.hw.model import hw_model_from_run
from ascim.models.mlp import build_mlp
from ascim.train.ad_loop import clip_scores, gather_vectors
from ascim.train.finetune import calibrate_clips
from ascim.train.loop import resolve_device
from ascim.train.metrics import auc_per_machine
from ascim.utils.checkpoint import load_run_checkpoint
from ascim.utils.config import load_hardware, load_models
from ascim.utils.logging import get_logger
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, create_run_dir, gpu_status, write_metrics
from ascim.utils.seeding import set_seed


def _mean(per_id: dict[int, dict[str, Any]], key: str) -> float:
    return sum(row[key] for row in per_id.values()) / len(per_id)


def main() -> Path:
    """Run the check and write a run directory."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--float-run", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()

    hw = load_hardware()
    checkpoint = load_run_checkpoint(args.float_run)
    float_config = yaml.safe_load((args.float_run / "config.yaml").read_text())
    if float_config["normalization"] != "per_mel_bin":
        raise RuntimeError("the hardware input needs the normalized features; the float run "
                           f"used normalization {float_config['normalization']!r}")
    spec = load_models(hw)[float_config["train"]["model"]]
    raw = float_config["ad"]    # as saved by AdConfig.to_dict: sample_rate also in features
    features = {k: v for k, v in raw["features"].items() if k != "sample_rate"}
    acfg = ad_config_from_dict({**raw, "features": features})
    cache = open_cache(acfg)
    if cache is None or cache.key != float_config["cache_key"]:
        raise RuntimeError("the feature cache of the float run "
                           f"({float_config['cache_key'][:16]}) was not found")
    seed, max_fpr = int(float_config["seed"]), float(float_config["train"]["max_fpr"])
    n_frames = cache.frames_per_vector
    device = resolve_device(args.device)
    input_clip = cache.input_clip(hw.hw_effects.input_clip.percentile)
    clip_cfg = hw.hw_effects.clip

    base = HwEffects.from_defaults(hw, b_w=None, sigma=None, input_clip_mode="global")
    conversions = {f"b_out {base.b_out}": dataclasses.replace(base, b_in=None),
                   f"b_out {base.b_out}, b_in {base.b_in}": base}
    finals = {"off": {"quantize_final": False},
              f"on ({base.clip_mode})": {"quantize_final": True},
              "on (ema_percentile)": {"quantize_final": True, "clip_mode": "ema_percentile"}}
    config = {
        "task": "ad_clip_check", "float_run": args.float_run.name,
        "checkpoint": checkpoint.provenance(), "cache_key": cache.key, "seed": seed,
        "conversions": {k: dataclasses.asdict(v) for k, v in conversions.items()},
        "final_layer": finals, "fine_tuning": "none", "input_clip": input_clip,
        "clip": dataclasses.asdict(clip_cfg), "max_fpr": max_fpr,
    }
    run_dir = create_run_dir("ad_clip_check", config, seed, runs_root=args.runs_root,
                             env_extra={"device": str(device), "gpu_status_at_start": gpu_status()})
    log = get_logger(run_dir).info

    train = cache.load("train").frames.to(device)
    test = cache.load("test")
    frames, labels, ids = test.frames.to(device), test.labels.numpy(), test.machine_ids.numpy()
    windows = train.unfold(1, n_frames, 1)
    n_vectors = windows.shape[0] * windows.shape[1]

    reference = build_mlp(spec)
    reference.load_state_dict(checkpoint.state)
    float_scores = clip_scores(reference.to(device), frames, n_frames, device).numpy()
    float_per_id = auc_per_machine(labels, float_scores, ids, max_fpr)
    float_auc, float_pauc = _mean(float_per_id, "auc"), _mean(float_per_id, "pauc")
    last = checkpoint.run_metrics["val_layer_statistics_folded"][-1]
    log(f"float: AUC {float_auc:.4f} pAUC {float_pauc:.4f} (run recorded "
        f"{checkpoint.run_metrics['test_auc']:.4f}); final layer pre-activation p99.9 "
        f"{last['p99_9_abs']:.3f}, max {last['max_abs']:.3f}")

    rows: list[dict[str, Any]] = []
    for conv_name, effects in conversions.items():
        for final_name, change in finals.items():
            for scheme in sorted(hw.schemes):
                point = dataclasses.replace(effects, **change)
                set_seed(seed)
                model, _ = hw_model_from_run(args.float_run, spec, hw, scheme, point,
                                             input_clip=input_clip, checkpoint=checkpoint)
                model.to(device)
                generator = torch.Generator().manual_seed(seed)
                count = clip_cfg.calibration_batches * clip_cfg.calibration_batch_size
                index = torch.randperm(n_vectors, generator=generator)[:count].to(device)
                clips = calibrate_clips(model, gather_vectors(windows, index),
                                        clip_cfg.calibration_batch_size,
                                        clip_cfg.calibration_batches, generator)
                scores = clip_scores(model, frames, n_frames, device).numpy()
                per_id = auc_per_machine(labels, scores, ids, max_fpr)
                final = model.summary()[-1]     # statistics of the last evaluation batch
                row = {
                    "conversions": conv_name, "final_quantizer": final_name, "scheme": scheme,
                    "auc": _mean(per_id, "auc"), "delta_auc": _mean(per_id, "auc") - float_auc,
                    "pauc": _mean(per_id, "pauc"),
                    "delta_pauc": _mean(per_id, "pauc") - float_pauc,
                    **{f"auc_id_{i:02d}": r["auc"] for i, r in per_id.items()},
                    "mean_score_ratio_vs_float": float(scores.mean() / float_scores.mean()),
                    "final_clip": clips[-1],
                    "final_clip_over_float_p99_9": (None if clips[-1] is None
                                                    else clips[-1] / last["p99_9_abs"]),
                }
                rows.append({**row, "final_layer_summary": final, "clips": clips})
                log(f"{conv_name} | final {final_name} | {scheme}: AUC {row['auc']:.4f} "
                    f"(Δ {row['delta_auc']:+.4f}) pAUC {row['pauc']:.4f} "
                    f"(Δ {row['delta_pauc']:+.4f}), score ratio "
                    f"{row['mean_score_ratio_vs_float']:.4f}, final clip {clips[-1]}")

    flat = [{k: v for k, v in r.items() if k not in ("final_layer_summary", "clips")}
            for r in rows]
    with (run_dir / "summary_clip_check.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    lines = ["# AD final-layer clipping check", "",
             f"Float run `{args.float_run.name}` (seed {seed}), no fine-tuning, b_w and cell "
             "noise off.", "",
             f"Float model: AUC {float_auc:.4f}, pAUC {float_pauc:.4f}. Final-layer "
             f"pre-activation on validation: 99.9th percentile {last['p99_9_abs']:.3f}, "
             f"max {last['max_abs']:.3f}.", "",
             "| Conversions | Final quantizer | Scheme | AUC | Δ AUC | pAUC | Δ pAUC | "
             "Mean score / float | Final clip |", "|---|---|---|---|---|---|---|---|---|"]
    for r in flat:
        clip = "—" if r["final_clip"] is None else f"{r['final_clip']:.3f}"
        lines.append(f"| {r['conversions']} | {r['final_quantizer']} | {r['scheme']} | "
                     f"{r['auc']:.4f} | {r['delta_auc']:+.4f} | {r['pauc']:.4f} | "
                     f"{r['delta_pauc']:+.4f} | {r['mean_score_ratio_vs_float']:.4f} | {clip} |")
    (run_dir / "summary_clip_check.md").write_text("\n".join(lines) + "\n")
    write_metrics(run_dir, {"float": {"auc": float_auc, "pauc": float_pauc,
                                      "per_id": float_per_id}, "rows": rows})
    print("\n".join(lines))
    return run_dir


if __name__ == "__main__":
    main()
