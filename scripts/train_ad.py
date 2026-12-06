"""Train a float anomaly-detection autoencoder, fold BatchNorm and evaluate.

Usage:
    python scripts/train_ad.py --config configs/train/ae_640_float.yaml --seeds 0 1 2
    python scripts/train_ad.py --config configs/train/ae_640_float.yaml --seeds 0 --epochs 5 --tag scout
    python scripts/train_ad.py --config ... --seeds 0 --normalization none --tag raw

One run directory per seed: ``runs/<timestamp>_<name>[_<tag>]_s<seed>_<suffix>/`` with
``config.yaml``, ``metrics.json`` (AUC and partial AUC per machine ID and averaged, before
and after folding; validation loss; per-layer pre-activation statistics),
``summary_curves.csv``, ``summary_per_id.csv``, ``summary_anomaly_scores.csv`` (one score
per test clip, for comparison with other implementations), ``feature_stats.json``,
``plots/curves.png`` and ``checkpoints/`` (BatchNorm model and folded model). With several
seeds a summary run directory holds mean ± std and the per-ID table.

Scoring follows the reference ``01_test.py``: the anomaly score of a clip is the mean
squared reconstruction error over its 196 vectors (frames 50..249 = the central 6.4 s);
AUC and pAUC (max_fpr) per machine ID, then the average over IDs.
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
import yaml

from ascim.data.ad_cache import AdCache, build_cache
from ascim.data.ad_config import NORMALIZATION_MODES, AdConfig, load_ad_config
from ascim.data.logmel import to_vectors
from ascim.models.mlp import build_mlp, count_parameters, fold_batchnorm
from ascim.train.ad_loop import (
    AdTrainConfig,
    clip_scores,
    keras_defaults,
    load_ad_train_config,
    train_autoencoder,
    vector_errors,
)
from ascim.train.loop import resolve_device
from ascim.train.metrics import auc_per_machine, layer_statistics
from ascim.utils.checkpoint import HASH_KEY, file_sha256
from ascim.utils.config import CONFIG_DIR, ModelSpec, load_hardware, load_models
from ascim.utils.logging import get_logger
from ascim.utils.provenance import (
    DEFAULT_RUNS_ROOT,
    REPO_ROOT,
    create_run_dir,
    gpu_status,
    write_metrics,
)
from ascim.utils.seeding import set_seed

FOLD_SCORE_RTOL = 1e-3        # folded vs BatchNorm model: relative difference of the clip scores
STATISTICS_VECTORS = 100_000  # validation vectors used for the per-layer statistics


def reference_target() -> dict[str, Any]:
    """The AD quality target of ``configs/references.yaml`` (``target``, ``tolerance``)."""
    return yaml.safe_load((CONFIG_DIR / "references.yaml").read_text())["targets"]["ad"]


def reference_check(auc: float) -> dict[str, Any]:
    """Whether ``auc`` reaches the target or comes within the tolerance of it."""
    ref = reference_target()
    return {"target": ref["target"], "tolerance": ref["tolerance"], "auc": auc,
            "pass": bool(auc >= ref["target"] - ref["tolerance"])}


def plot_curves(history: list[dict[str, Any]], path: Path) -> None:
    """Save the training and validation loss curves."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    epochs = [h["epoch"] for h in history]
    ax.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax.plot(epochs, [h["val_loss"] for h in history], label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE loss")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _mean(per_id: dict[int, dict[str, Any]], key: str) -> float:
    return statistics.mean(row[key] for row in per_id.values())


def run_seed(args: argparse.Namespace, tcfg: AdTrainConfig, acfg: AdConfig, cache: AdCache,
             spec: ModelSpec, normalization: str, seed: int, name: str) -> dict[str, Any]:
    """Train, fold and evaluate one seed; return its headline numbers."""
    device = resolve_device(tcfg.device)
    epochs = args.epochs if args.epochs is not None else tcfg.epochs
    config = {
        "task": "train_float_ad", "train": dataclasses.asdict(tcfg), "epochs_run": epochs,
        "seed": seed, "ad": acfg.to_dict(), "normalization": normalization,
        "frames_per_vector": spec.layers[0].n_in // acfg.features.n_mels,
        "cache_key": cache.key, "model": dataclasses.asdict(spec), "tag": args.tag,
    }
    env_extra = {"device": str(device), "gpu_status_at_start": gpu_status()}
    run_dir = create_run_dir(f"{name}_s{seed}", config, seed, runs_root=args.runs_root,
                             env_extra=env_extra)
    logger = get_logger(run_dir)
    logger.info("device %s, GPU status at start: %s", device, env_extra["gpu_status_at_start"])
    generator = set_seed(seed)
    n_frames = spec.layers[0].n_in // acfg.features.n_mels   # frames per vector of this model
    train, val, test = (cache.load(part, normalization, n_frames)
                        for part in ("train", "val", "test"))
    logger.info("train %d clips (%d vectors), validation %d clips, test %d clips, "
                "normalization %s", train.frames.shape[0],
                train.frames.shape[0] * (train.frames.shape[1] - n_frames + 1),
                val.frames.shape[0],
                test.frames.shape[0], normalization)

    model = keras_defaults(build_mlp(spec, batchnorm=tcfg.batchnorm), tcfg)
    history = train_autoencoder(model, train.frames, val.frames, n_frames, tcfg, generator,
                                device, epochs=epochs, log=logger.info)
    folded = fold_batchnorm(model).to(device)
    weights, biases = count_parameters(folded)
    if weights != spec.weights:
        raise RuntimeError(f"folded model has {weights} weights, models.yaml says {spec.weights}")

    labels, ids = test.labels.numpy(), test.machine_ids.numpy()
    scores_bn = clip_scores(model, test.frames, n_frames, device).numpy()
    scores = clip_scores(folded, test.frames, n_frames, device).numpy()
    per_id = auc_per_machine(labels, scores, ids, tcfg.max_fpr)
    per_id_bn = auc_per_machine(labels, scores_bn, ids, tcfg.max_fpr)
    fold_diff = float((abs(scores - scores_bn) / scores_bn).max())
    val_vectors = to_vectors(val.frames, n_frames)[:STATISTICS_VECTORS].to(device)
    metrics: dict[str, Any] = {
        "name": name, "seed": seed, "epochs": epochs, "cache_key": cache.key,
        "device": str(device), "normalization": normalization, "frames_per_vector": n_frames,
        "max_fpr": tcfg.max_fpr,
        "parameters": {"weights": weights, "biases": biases, "weights_expected": spec.weights},
        "split": cache.meta["split"],
        "train_loss": history[-1]["train_loss"], "val_loss_bn": history[-1]["val_loss"],
        "val_loss": float(vector_errors(folded, val.frames, n_frames, device).mean()),
        "seconds_per_epoch": statistics.mean(h["seconds"] for h in history),
        "test_auc": _mean(per_id, "auc"), "test_pauc": _mean(per_id, "pauc"),
        "test_auc_bn": _mean(per_id_bn, "auc"), "test_pauc_bn": _mean(per_id_bn, "pauc"),
        "test_per_id": per_id,
        "test_fold_max_relative_score_diff": fold_diff,
        "fold_ok": bool(fold_diff <= FOLD_SCORE_RTOL),
        "val_layer_statistics_folded": layer_statistics(folded, val_vectors),
    }
    metrics["reference_check"] = reference_check(metrics["test_auc"])
    suspect = []
    if any(s["collapsed"] for s in metrics["val_layer_statistics_folded"]):
        suspect.append("a layer's output std < 1e-3 x max|pre-activation|")
    if metrics["test_auc"] <= 0.5:
        suspect.append("test AUC at or below chance")
    if not metrics["fold_ok"]:
        suspect.append("folded model does not match the BatchNorm model")
    metrics["suspect"] = suspect

    with (run_dir / "summary_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (run_dir / "summary_per_id.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["machine_id", "auc", "pauc", "n_normal", "n_anomaly"])
        for machine_id, row in per_id.items():
            writer.writerow([machine_id, row["auc"], row["pauc"], row["n_normal"],
                             row["n_anomaly"]])
        writer.writerow(["average", metrics["test_auc"], metrics["test_pauc"], "", ""])
    with (run_dir / "summary_anomaly_scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "machine_id", "label", "score"])
        writer.writerows(zip(test.clip_names, ids.tolist(), labels.tolist(), scores.tolist(),
                             strict=True))
    plot_curves(history, run_dir / "plots" / "curves.png")
    if normalization != "none":       # the input clip of this run's inputs, saved in the stats file
        cache.input_clip(load_hardware().hw_effects.input_clip.percentile, normalization, n_frames)
    shutil.copy(cache.stats_path, run_dir / cache.stats_path.name)
    (run_dir / "checkpoints").mkdir()
    torch.save(model.state_dict(), run_dir / "checkpoints" / "last_bn.pt")
    torch.save(folded.state_dict(), run_dir / "checkpoints" / "folded.pt")
    metrics[HASH_KEY] = {n: file_sha256(run_dir / "checkpoints" / n)
                         for n in ("last_bn.pt", "folded.pt")}  # *.pt is not in git
    write_metrics(run_dir, metrics)
    logger.info("seed %d: val loss %.5f, test AUC %.4f pAUC %.4f (BN %.4f), per ID %s, "
                "%.1f s per epoch, suspect: %s", seed, metrics["val_loss"], metrics["test_auc"],
                metrics["test_pauc"], metrics["test_auc_bn"],
                {i: round(r["auc"], 4) for i, r in per_id.items()},
                metrics["seconds_per_epoch"], suspect or "no")
    return {"seed": seed, "run_dir": run_dir.name, "val_loss": metrics["val_loss"],
            "test_auc": metrics["test_auc"], "test_pauc": metrics["test_pauc"],
            **{f"auc_id_{i:02d}": r["auc"] for i, r in per_id.items()},
            **{f"pauc_id_{i:02d}": r["pauc"] for i, r in per_id.items()},
            "seconds_per_epoch": metrics["seconds_per_epoch"], "fold_ok": metrics["fold_ok"],
            "suspect": "; ".join(suspect)}


def main() -> list[dict[str, Any]]:
    """Run all requested seeds and write the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="model seeds (default: seeds of configs/hardware.yaml)")
    parser.add_argument("--epochs", type=int, default=None, help="override (scout runs)")
    parser.add_argument("--normalization", choices=NORMALIZATION_MODES, default=None,
                        help="override normalization.mode of the AD config")
    parser.add_argument("--ad-config", type=Path, default=None, help="override the AD config")
    parser.add_argument("--tag", default="", help="short label added to the run name")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()

    tcfg = load_ad_train_config(args.config)
    hw = load_hardware()
    spec = load_models(hw)[tcfg.model]
    acfg = load_ad_config(args.ad_config or REPO_ROOT / tcfg.ad_config)
    if spec.layers[0].n_in % acfg.features.n_mels:
        raise RuntimeError(f"{spec.name} takes {spec.layers[0].n_in} inputs, not a multiple of "
                           f"{acfg.features.n_mels} mel bins")
    normalization = args.normalization or acfg.normalization.mode
    cache, built = build_cache(acfg, log=print)
    print(f"cache {cache.directory} ({'built' if built else 'reused'})")
    seeds = args.seeds if args.seeds is not None else list(hw.seeds)
    name = tcfg.name + (f"_{args.tag}" if args.tag else "")
    rows = [run_seed(args, tcfg, acfg, cache, spec, normalization, seed, name) for seed in seeds]

    if len(rows) > 1:
        numeric = [k for k in rows[0] if k.startswith(("test_", "auc_id_", "pauc_id_", "val_"))]
        summary: dict[str, Any] = {"name": name, "seeds": seeds, "runs": rows,
                                   "cache_key": cache.key, "normalization": normalization}
        for key in numeric:
            values = [r[key] for r in rows]
            summary[f"{key}_mean"] = statistics.mean(values)
            summary[f"{key}_std"] = statistics.stdev(values)
        summary["reference_check"] = reference_check(summary["test_auc_mean"])
        config = {"task": "train_float_ad_summary", "name": name, "seeds": seeds,
                  "cache_key": cache.key, "normalization": normalization,
                  "runs": [r["run_dir"] for r in rows]}
        run_dir = create_run_dir(f"{name}_summary", config, seed=0, runs_root=args.runs_root)
        with (run_dir / f"summary_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_metrics(run_dir, summary)
        check = summary["reference_check"]
        print(f"test AUC {summary['test_auc_mean']:.4f} ± {summary['test_auc_std']:.4f}, pAUC "
              f"{summary['test_pauc_mean']:.4f} ± {summary['test_pauc_std']:.4f} over seeds "
              f"{seeds}; reference check (target {check['target']}, tolerance "
              f"{check['tolerance']}): {'pass' if check['pass'] else 'FAIL'} ({run_dir})")
    return rows


if __name__ == "__main__":
    main()
