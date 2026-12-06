"""Train a float KWS model, fold BatchNorm and evaluate.

Usage:
    python scripts/train.py --config configs/train/kws_fc_float.yaml --seeds 0 1 2
    python scripts/train.py --config configs/train/kws_fc_float.yaml --seeds 0 --epochs 5 --tag scout
    python scripts/train.py --config ... --seeds 0 --time-shift-ms 100 --tag shift100

One run directory per seed: ``runs/<timestamp>_<name>[_<tag>]_s<seed>_<suffix>/`` with
``config.yaml``, ``metrics.json`` (validation/test accuracy before and after folding,
confusion matrix, per-class accuracy, per-layer pre-activation statistics),
``summary_curves.csv``, ``feature_stats.json``, ``plots/curves.png`` and
``checkpoints/`` (BatchNorm model and folded model). With several seeds a summary
run directory holds mean ± std.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import shutil
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from ascim.data.kws_cache import KwsCache, build_cache
from ascim.data.kws_config import KwsConfig, load_kws_config
from ascim.models.mlp import build_mlp, count_parameters, fold_batchnorm
from ascim.models.workload import HostOps, host_wrap
from ascim.train.loop import (
    TrainConfig,
    flat_part,
    load_train_config,
    predict,
    resolve_device,
    train_float,
)
from ascim.train.metrics import (
    accuracy,
    confusion_matrix,
    layer_statistics,
    per_class_accuracy,
)
from ascim.utils.checkpoint import HASH_KEY, file_sha256
from ascim.utils.config import (
    HardwareConfig,
    ModelSpec,
    load_hardware,
    load_models,
    load_workloads,
)
from ascim.utils.logging import get_logger
from ascim.utils.provenance import (
    DEFAULT_RUNS_ROOT,
    REPO_ROOT,
    create_run_dir,
    gpu_status,
    write_metrics,
)
from ascim.utils.seeding import set_seed

FOLD_LOGIT_ATOL = 1e-4


def plot_curves(history: list[dict[str, Any]], path: Path, best_epoch: int) -> None:
    """Save loss and accuracy curves."""
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, key in zip(axes, ("loss", "accuracy"), strict=True):
        ax.plot(epochs, [h[f"train_{key}"] for h in history], label="train (augmented)")
        ax.plot(epochs, [h[f"val_{key}"] for h in history], label="validation")
        ax.axvline(best_epoch, color="gray", linestyle=":", label="best validation epoch")
        ax.set_xlabel("epoch")
        ax.set_ylabel(key)
        ax.grid(True, alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _workload_config(name: str) -> dict[str, Any] | None:
    workload = load_workloads().get(name)
    return None if workload is None else dataclasses.asdict(workload)


def run_seed(args: argparse.Namespace, tcfg: TrainConfig, kcfg: KwsConfig, cache: KwsCache,
             spec: ModelSpec, hw: HardwareConfig, seed: int, name: str) -> dict[str, Any]:
    """Train, fold and evaluate one seed; return its headline numbers."""
    device = resolve_device(tcfg.device)
    epochs = args.epochs if args.epochs is not None else tcfg.epochs
    config = {
        "task": "train_float", "train": dataclasses.asdict(tcfg), "epochs_run": epochs,
        "seed": seed, "data_seed": kcfg.composition.data_seed, "kws": kcfg.to_dict(),
        "cache_key": cache.key, "model": dataclasses.asdict(spec), "tag": args.tag,
        "workload": _workload_config(spec.name),
    }
    env_extra = {"device": str(device), "gpu_status_at_start": gpu_status()}
    run_dir = create_run_dir(f"{name}_s{seed}", config, seed, runs_root=args.runs_root,
                             env_extra=env_extra)
    logger = get_logger(run_dir)
    logger.info("device %s, GPU status at start: %s", device, env_extra["gpu_status_at_start"])
    generator = set_seed(seed)
    # the checkpoints hold the chip chain only; the host steps (windows, average) wrap it
    workload = load_workloads().get(spec.name)
    core = build_mlp(spec, batchnorm=tcfg.batchnorm)
    result = train_float(host_wrap(core, workload), cache, tcfg, generator, device,
                         epochs=epochs, log=logger.info)

    folded = fold_batchnorm(core).to(device)
    folded_model = host_wrap(folded, workload)
    weights, biases = count_parameters(folded)
    if weights != spec.weights:
        raise RuntimeError(f"folded model has {weights} weights, models.yaml says {spec.weights}")
    names = list(kcfg.dataset.label_names)
    metrics: dict[str, Any] = {
        "name": name, "seed": seed, "epochs": epochs, "best_epoch": result.best_epoch,
        "cache_key": cache.key, "device": str(device),
        "parameters": {"weights": weights, "biases": biases,
                       "weights_expected": spec.weights},
        "time_shift_ms": kcfg.augmentation.time_shift_ms,
    }
    for part in ("val", "test"):
        x, y = flat_part(cache, part, device)
        logits_bn, logits_folded = predict(result.model, x), predict(folded_model, x)
        metrics[f"{part}_accuracy_bn"] = accuracy(logits_bn, y)
        metrics[f"{part}_accuracy"] = accuracy(logits_folded, y)
        metrics[f"{part}_fold_max_logit_diff"] = float((logits_bn - logits_folded).abs().max())
        metrics[f"{part}_fold_same_predictions"] = bool(
            torch.equal(logits_bn.argmax(1), logits_folded.argmax(1)))
        if part == "test":
            confusion = confusion_matrix(logits_folded, y, len(names))
            metrics["test_confusion_matrix"] = {"labels": names, "rows_true_cols_predicted":
                                                confusion.tolist()}
            metrics["test_per_class_accuracy"] = dict(
                zip(names, per_class_accuracy(confusion), strict=True))
        else:
            # per pass: for a windowed workload the statistics cover all windows
            metrics["val_layer_statistics_folded"] = layer_statistics(
                folded, HostOps(workload).before(x))
    metrics["fold_ok"] = all(
        metrics[f"{p}_fold_same_predictions"]
        and metrics[f"{p}_fold_max_logit_diff"] <= FOLD_LOGIT_ATOL for p in ("val", "test"))
    chance = 1.0 / len(names)
    suspect = []
    if any(s["collapsed"] for s in metrics["val_layer_statistics_folded"]):
        suspect.append("a layer's output std < 1e-3 x max|pre-activation|")
    if metrics["val_accuracy"] < 2 * chance:
        suspect.append("validation accuracy below 2x chance")
    if not metrics["fold_ok"]:
        suspect.append("folded model does not match the BatchNorm model")
    metrics["suspect"] = suspect

    with (run_dir / "summary_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.history[0]))
        writer.writeheader()
        writer.writerows(result.history)
    plot_curves(result.history, run_dir / "plots" / "curves.png", result.best_epoch)
    cache.input_clip(load_hardware().hw_effects.input_clip.percentile)  # saved in the stats file
    shutil.copy(cache.stats_path, run_dir / cache.stats_path.name)
    (run_dir / "checkpoints").mkdir()
    torch.save(core.state_dict(), run_dir / "checkpoints" / "best_bn.pt")
    torch.save(folded.state_dict(), run_dir / "checkpoints" / "folded.pt")
    metrics[HASH_KEY] = {name: file_sha256(run_dir / "checkpoints" / name)
                         for name in ("best_bn.pt", "folded.pt")}  # *.pt is not in git
    write_metrics(run_dir, metrics)
    logger.info("seed %d: best epoch %d, val %.4f, test %.4f (BN %.4f), fold max logit diff "
                "%.2e, suspect: %s", seed, result.best_epoch, metrics["val_accuracy"],
                metrics["test_accuracy"], metrics["test_accuracy_bn"],
                metrics["test_fold_max_logit_diff"], suspect or "no")
    return {"seed": seed, "run_dir": run_dir.name, "best_epoch": result.best_epoch,
            "val_accuracy": metrics["val_accuracy"], "test_accuracy": metrics["test_accuracy"],
            "test_accuracy_bn": metrics["test_accuracy_bn"], "fold_ok": metrics["fold_ok"],
            "suspect": "; ".join(suspect)}


def main() -> list[dict[str, Any]]:
    """Run all requested seeds and write the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="model seeds (default: seeds of configs/hardware.yaml)")
    parser.add_argument("--epochs", type=int, default=None, help="override (scout runs)")
    parser.add_argument("--time-shift-ms", type=float, default=None,
                        help="override augmentation.time_shift_ms (builds that cache if missing)")
    parser.add_argument("--kws-config", type=Path, default=None, help="override the KWS config")
    parser.add_argument("--tag", default="", help="short label added to the run name")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()

    tcfg = load_train_config(args.config)
    hw = load_hardware()
    spec = load_models(hw)[tcfg.model]
    kcfg = load_kws_config(args.kws_config or REPO_ROOT / tcfg.kws_config)
    if args.time_shift_ms is not None:
        kcfg = dataclasses.replace(kcfg, augmentation=dataclasses.replace(
            kcfg.augmentation, time_shift_ms=args.time_shift_ms))
    cache, built = build_cache(kcfg, log=print)
    print(f"cache {cache.directory} ({'built' if built else 'reused'})")
    seeds = args.seeds if args.seeds is not None else list(hw.seeds)
    name = tcfg.name + (f"_{args.tag}" if args.tag else "")
    rows = [run_seed(args, tcfg, kcfg, cache, spec, hw, seed, name) for seed in seeds]

    if len(rows) > 1:
        summary: dict[str, Any] = {"name": name, "seeds": seeds, "runs": rows,
                                   "cache_key": cache.key}
        for key in ("val_accuracy", "test_accuracy"):
            values = [r[key] for r in rows]
            summary[f"{key}_mean"] = statistics.mean(values)
            summary[f"{key}_std"] = statistics.stdev(values)
        config = {"task": "train_float_summary", "name": name, "seeds": seeds,
                  "cache_key": cache.key, "runs": [r["run_dir"] for r in rows]}
        run_dir = create_run_dir(f"{name}_summary", config, seed=0, runs_root=args.runs_root)
        with (run_dir / f"summary_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_metrics(run_dir, summary)
        print(f"test accuracy {summary['test_accuracy_mean']:.4f} ± "
              f"{summary['test_accuracy_std']:.4f} over seeds {seeds} ({run_dir})")
    return rows


if __name__ == "__main__":
    main()
