"""Sweep runner: hardware-aware fine-tune and evaluation of every sweep point.

For every seed the sweep starts from that seed's folded float checkpoint
(path from the sweep file, SHA-256 verified; no float training here). For
every scheme and point it builds the hardware model, calibrates the output
clips with the hardware model itself, evaluates it without fine-tuning
("before": the no-retraining robustness), fine-tunes it and evaluates again
("after"). Evaluation always uses the fixed chip instances.

Resume: a (seed, scheme, point) whose run directory already holds a complete
``metrics.json`` for the same resolved config (which includes the checkpoint
hash) AND the same git commit is not run again; its metrics are reused.
``allow_other_commit`` also reuses runs from another commit; the summary
lists every reused run with its commit, and all commits and dirty flags.

One run directory per (seed, scheme, point), plus a summary run directory
with ``summary_<name>.csv``, ``summary_<name>.md`` and all raw values
(seeds × chips) in ``metrics.json``.

Statistics (docs/spec.md §5 rule 5): mean ± std across seeds of the per-seed
chip mean; the chip-to-chip std (over the chip instances, averaged over
seeds) is a separate column.

Workloads: what differs between KWS and AD (data, calibration batches,
fine-tune loss, evaluation) sits behind a task object, :class:`KwsTask` or
:class:`AdTask`. The KWS task calls exactly the code the runner used before.
The keys named ``*_accuracy*`` and ``test_*`` hold the sweep metric of the
workload: top-1 accuracy for KWS, the AUC (mean over machine IDs) for AD;
every run and summary records it under ``metric``. AD runs also carry the
partial AUC and the validation reconstruction loss; they have no validation
AUC (the validation clips are all normal), so ``val_accuracy_*`` is ``None``.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from ascim.data.ad_cache import AdCache
from ascim.data.ad_cache import open_cache as open_ad_cache
from ascim.data.ad_config import AdConfig
from ascim.data.kws_cache import KwsCache, open_cache
from ascim.data.kws_config import KwsConfig
from ascim.data.logmel import to_vectors
from ascim.hw.effects import HwEffects
from ascim.hw.model import HwMLP, clip_init_from_metrics, hw_model_from_run
from ascim.sweep.checks import (
    AdSuspectRules,
    SuspectRules,
    clip_flags,
    flat_loss_flags,
    layer_flags,
    load_ad_run_rules,
    monotonic_flags,
)
from ascim.sweep.config import SweepConfig, SweepPoint
from ascim.sweep.report import METRIC_NAME, plot_effect, render_findings, swept_effects
from ascim.train.ad_loop import gather_vectors
from ascim.train.finetune import (
    Part,
    calibrate_clips,
    evaluate_autoencoder_chips,
    evaluate_chips,
    finetune,
    finetune_autoencoder,
)
from ascim.train.loop import flat_part
from ascim.utils.checkpoint import HASH_KEY, LoadedCheckpoint, file_sha256, load_run_checkpoint
from ascim.utils.config import HardwareConfig, ModelSpec, load_workloads
from ascim.utils.logging import get_logger
from ascim.utils.provenance import (
    DEFAULT_RUNS_ROOT,
    create_run_dir,
    git_state,
    gpu_status,
    write_metrics,
)
from ascim.utils.seeding import set_seed

Log = Callable[[str], None]
EVAL_PARTS = ("val", "test")
SUMMARY_COLUMNS = [
    "scheme", "point", "effect", "value", "b_out", "b_in", "b_w", "sigma", "clip_mode",
    "weight_range", "n_seeds", "n_chips",
    "float_test", "test_before_mean", "test_before_std", "test_after_mean", "test_after_std",
    "drop_vs_float_before_pp", "drop_vs_float_after_pp", "chip_std_after_pp",
    "val_after_mean", "clamped_fraction", "fraction_at_clip", "clip_ratio_max",
    "w_scale_over_max", "suspect_before", "suspect",
]


def config_hash(config: dict[str, Any]) -> str:
    """SHA-256 of a resolved run config (canonical JSON)."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def find_completed(runs_root: Path | None, name: str, digest: str,
                   allow_other_commit: bool = False) -> dict[str, Any] | None:
    """Metrics of the newest complete run with the same config hash and git commit, if any.

    With ``allow_other_commit`` a run from another commit is accepted too.
    ``_INVALID`` runs are never reused. The result carries ``resumed_git_commit``
    and ``resumed_other_commit`` (the run came from a different git commit).
    """
    root = Path(runs_root) if runs_root is not None else DEFAULT_RUNS_ROOT
    commit, _ = git_state()
    for run_dir in sorted(root.glob(f"*_{name}_????"), reverse=True):
        try:
            config = yaml.safe_load((run_dir / "config.yaml").read_text())
            metrics = json.loads((run_dir / "metrics.json").read_text())
            run_commit = (run_dir / "git_commit").read_text().strip()
        except (OSError, ValueError):
            continue
        if (config.get("config_hash") == digest and metrics.get("complete") is True
                and (run_commit == commit or allow_other_commit)):
            return {**metrics, "resumed_git_commit": run_commit,
                    "resumed_other_commit": run_commit != commit}
    return None


def _mean(values: list[float]) -> float:
    return statistics.mean(values)


def _std(values: list[float]) -> float | None:
    return statistics.stdev(values) if len(values) > 1 else None


def _worst_layer(layers_per_chip: list[list[dict[str, Any]]], key: str) -> float:
    """Mean over chips of the largest per-layer value of ``key``."""
    def value(s: dict[str, Any]) -> float:
        v = s.get(key)
        if isinstance(v, dict):
            return float(v.get("all", 0.0))
        return 0.0 if v is None else float(v)
    return _mean([max(value(s) for s in layers) for layers in layers_per_chip])


class _Parts:
    """Cache parts on the device, loaded once and shared by all points."""

    def __init__(self, cache: KwsCache, device: torch.device) -> None:
        self.cache, self.device = cache, device
        self._loaded: dict[str, Part] = {}

    def get(self, name: str) -> Part:
        if name not in self._loaded:
            self._loaded[name] = flat_part(self.cache, name, self.device)
        return self._loaded[name]


def load_float_run(cfg: SweepConfig, seed: int, cache: KwsCache | AdCache) -> LoadedCheckpoint:
    """The seed's verified float checkpoint; raises if it does not fit this sweep."""
    checkpoint = load_run_checkpoint(cfg.float_runs[seed])   # raises if missing / hash mismatch
    metrics = checkpoint.run_metrics
    if metrics.get("seed") != seed:
        raise RuntimeError(f"{cfg.float_runs[seed]}: float run has seed {metrics.get('seed')}, "
                           f"the sweep expects {seed}")
    if metrics.get("cache_key") != cache.key:
        raise RuntimeError(f"{cfg.float_runs[seed]}: float run used feature cache "
                           f"{str(metrics.get('cache_key'))[:16]}, the sweep uses {cache.key[:16]}")
    return checkpoint


def calibrated_model(
    checkpoint: LoadedCheckpoint, spec: ModelSpec, hw: HardwareConfig, scheme: str,
    effects: HwEffects, cache: KwsCache, parts: _Parts, seed: int, device: torch.device,
) -> tuple[HwMLP, torch.Generator, dict[str, Any]]:
    """Hardware model of a point, ready to evaluate: the one code path of sweeps and checks.

    Seeds everything with ``seed`` (``set_seed``), builds the model from the
    verified float checkpoint and sets the output clips with the calibration
    pass (``clip.calibration_batches`` train batches of
    ``clip.calibration_batch_size`` through the hardware model, training noise
    on, no gradient).

    Returns ``(model, shuffle generator, info)``; ``info`` holds the clip
    start values, the float statistic for comparison, and the seeds used.
    """
    clip = hw.hw_effects.clip
    metrics = checkpoint.run_metrics
    clip_float, statistic = clip_init_from_metrics(metrics, clip.percentile)
    input_clip = cache.input_clip(hw.hw_effects.input_clip.percentile)
    generator = set_seed(seed)
    model, _ = hw_model_from_run(checkpoint.path.parent.parent, spec, hw, scheme, effects,
                                 input_clip=input_clip, checkpoint=checkpoint)
    model.to(device)
    first_part = parts.get(cache.train_part(int(metrics["epochs"])))[0]
    clip_start = calibrate_clips(model, first_part, clip.calibration_batch_size,
                                 clip.calibration_batches, torch.Generator().manual_seed(seed))
    return model, generator, {
        "clip_float_statistic": clip_float, "clip_float_statistic_name": statistic,
        "clip_start": clip_start, "input_clip": input_clip if effects.b_in is not None else None,
        "calibration": {"batches": clip.calibration_batches,
                        "batch_size": clip.calibration_batch_size, "generator_seed": seed},
    }


class KwsTask:
    """KWS (top-1 accuracy): the data and steps of a sweep point (the original sweep path)."""

    metric = "accuracy"
    eval_parts = EVAL_PARTS

    def __init__(self, cfg: SweepConfig, kcfg: KwsConfig, cache: KwsCache,
                 device: torch.device) -> None:
        self.cfg, self.kcfg, self.cache = cfg, kcfg, cache
        self.parts = _Parts(cache, device)
        self.data_seed: int | None = kcfg.composition.data_seed

    def check_float_run(self, checkpoint: LoadedCheckpoint) -> None:
        """Nothing beyond :func:`load_float_run`."""

    def config_extra(self) -> dict[str, Any]:
        """Extra entries of a point's resolved config (none for KWS)."""
        return {}

    def input_clip(self, hw: HardwareConfig) -> dict[str, Any]:
        return self.cache.input_clip(hw.hw_effects.input_clip.percentile)

    def first_epoch(self, float_metrics: dict[str, Any]) -> int:
        return int(float_metrics["epochs"])

    def float_metric(self, float_metrics: dict[str, Any]) -> dict[str, Any]:
        return {"test": float_metrics["test_accuracy"], "val": float_metrics["val_accuracy"]}

    def calibrated_model(self, checkpoint: LoadedCheckpoint, spec: ModelSpec, hw: HardwareConfig,
                         scheme: str, effects: HwEffects, seed: int, device: torch.device,
                         ) -> tuple[HwMLP, torch.Generator, dict[str, Any]]:
        return calibrated_model(checkpoint, spec, hw, scheme, effects, self.cache, self.parts,
                                seed, device)

    def evaluate(self, model: HwMLP, chip_seeds: list[int]) -> dict[str, Any]:
        return evaluate_chips(model, {name: self.parts.get(name) for name in EVAL_PARTS},
                              chip_seeds)

    def finetune(self, model: HwMLP, generator: torch.Generator, first_epoch: int,
                 on_epoch: Callable[[int], dict[str, Any]] | None, log: Log,
                 ) -> list[dict[str, Any]]:
        return finetune(model, self.parts.get, self.cache.train_part, self.cfg.finetune,
                        generator, self.cfg.finetune_epochs, first_epoch,
                        on_epoch=on_epoch, log=log)

    def extra_metrics(self, before: dict[str, Any], after: dict[str, Any],
                      float_metrics: dict[str, Any]) -> dict[str, Any]:
        """Extra entries of a point's metrics (none for KWS)."""
        return {}

    def history_flags(self, history: list[dict[str, Any]]) -> list[str]:
        """SUSPECT flags from the fine-tune history (none for KWS)."""
        return []


class AdTask:
    """Anomaly detection with an autoencoder (AUC, mean over machine IDs).

    The model's frames per vector come from its input size; the input
    normalization is the one of the float runs (all seeds must agree). The
    normalized log-mel frames of train, validation and test stay on the
    device; vectors are gathered from them per batch.
    """

    metric = "auc"
    eval_parts = ("test",)
    STATISTICS_VECTORS = 16384     # validation vectors of the per-layer statistics batch

    def __init__(self, cfg: SweepConfig, acfg: AdConfig, cache: AdCache, spec: ModelSpec,
                 float_metrics: dict[str, Any], device: torch.device,
                 ad_rules: AdSuspectRules | None = None) -> None:
        self.cfg, self.acfg, self.cache, self.device = cfg, acfg, cache, device
        self.ad_rules = ad_rules or load_ad_run_rules()
        self.data_seed: int | None = None
        self.normalization = str(float_metrics["normalization"])
        self.max_fpr = float(float_metrics["max_fpr"])
        self.n_frames = spec.layers[0].n_in // acfg.features.n_mels
        if self.normalization == "none":
            raise RuntimeError("the hardware input needs normalized features; the float runs "
                               "used normalization 'none'")
        if int(float_metrics["frames_per_vector"]) != self.n_frames:
            raise RuntimeError("the float runs do not have this model's frames per vector")
        train, val, test = (cache.load(part, self.normalization, self.n_frames)
                            for part in ("train", "val", "test"))
        self.windows = train.frames.to(device).unfold(1, self.n_frames, 1)
        self.val_frames, self.test_frames = val.frames.to(device), test.frames.to(device)
        self.labels, self.machine_ids = test.labels.numpy(), test.machine_ids.numpy()
        vectors = to_vectors(self.val_frames, self.n_frames)
        step = max(1, vectors.shape[0] // self.STATISTICS_VECTORS)
        self.statistics_vectors = vectors[::step][: self.STATISTICS_VECTORS].contiguous()

    def check_float_run(self, checkpoint: LoadedCheckpoint) -> None:
        """Every seed's float run must use the same normalization and frame count."""
        m = checkpoint.run_metrics
        if (m.get("normalization"), m.get("frames_per_vector")) != (self.normalization,
                                                                    self.n_frames):
            raise RuntimeError(f"{checkpoint.path}: float run has normalization "
                               f"{m.get('normalization')!r}, {m.get('frames_per_vector')} frames; "
                               f"the sweep uses {self.normalization!r}, {self.n_frames}")

    def config_extra(self) -> dict[str, Any]:
        """Extra entries of a point's resolved config."""
        return {"workload_type": "ad", "metric": self.metric,
                "normalization": self.normalization, "frames_per_vector": self.n_frames,
                "max_fpr": self.max_fpr,
                "finetune_epoch_fraction": self.cfg.finetune_epoch_fraction,
                "finetune_loss": "mse against the un-quantized input",
                "suspect_rules_ad": dataclasses.asdict(self.ad_rules)}

    def input_clip(self, hw: HardwareConfig) -> dict[str, Any]:
        return self.cache.input_clip(hw.hw_effects.input_clip.percentile, self.normalization,
                                     self.n_frames)

    def first_epoch(self, float_metrics: dict[str, Any]) -> int:
        return 0      # no augmented copies to continue

    def float_metric(self, float_metrics: dict[str, Any]) -> dict[str, Any]:
        return {"test": float_metrics["test_auc"], "val": None}

    def calibrated_model(self, checkpoint: LoadedCheckpoint, spec: ModelSpec, hw: HardwareConfig,
                         scheme: str, effects: HwEffects, seed: int, device: torch.device,
                         ) -> tuple[HwMLP, torch.Generator, dict[str, Any]]:
        """As :func:`calibrated_model`, with random training vectors as calibration batches."""
        clip = hw.hw_effects.clip
        clip_float, statistic = clip_init_from_metrics(checkpoint.run_metrics, clip.percentile)
        input_clip = self.input_clip(hw)
        generator = set_seed(seed)
        model, _ = hw_model_from_run(checkpoint.path.parent.parent, spec, hw, scheme, effects,
                                     input_clip=input_clip, checkpoint=checkpoint)
        model.to(device)
        calibration = torch.Generator().manual_seed(seed)
        n = self.windows.shape[0] * self.windows.shape[1]
        count = clip.calibration_batches * clip.calibration_batch_size
        index = torch.randperm(n, generator=calibration)[:count].to(device)
        clip_start = calibrate_clips(model, gather_vectors(self.windows, index),
                                     clip.calibration_batch_size, clip.calibration_batches,
                                     calibration)
        return model, generator, {
            "clip_float_statistic": clip_float, "clip_float_statistic_name": statistic,
            "clip_start": clip_start,
            "input_clip": input_clip if effects.b_in is not None else None,
            "calibration": {"batches": clip.calibration_batches,
                            "batch_size": clip.calibration_batch_size, "generator_seed": seed},
        }

    def evaluate(self, model: HwMLP, chip_seeds: list[int]) -> dict[str, Any]:
        return evaluate_autoencoder_chips(
            model, self.test_frames, self.labels, self.machine_ids, self.val_frames,
            self.statistics_vectors, self.n_frames, chip_seeds, self.max_fpr)

    def finetune(self, model: HwMLP, generator: torch.Generator, first_epoch: int,
                 on_epoch: Callable[[int], dict[str, Any]] | None, log: Log,
                 ) -> list[dict[str, Any]]:
        return finetune_autoencoder(model, self.windows, self.cfg.finetune, generator,
                                    self.cfg.finetune_epochs, self.cfg.finetune_epoch_fraction,
                                    on_epoch=on_epoch, log=log)

    def extra_metrics(self, before: dict[str, Any], after: dict[str, Any],
                      float_metrics: dict[str, Any]) -> dict[str, Any]:
        """Partial AUC and validation loss (chip means), before and after fine-tuning."""
        return {
            "metric": self.metric, "float_test_pauc": float_metrics["test_pauc"],
            "float_val_loss": float_metrics["val_loss"],
            "test_pauc_before": _mean(before["test_pauc"]),
            "test_pauc_after": _mean(after["test_pauc"]),
            "val_loss_before": _mean(before["val_loss"]),
            "val_loss_after": _mean(after["val_loss"]),
        }

    def history_flags(self, history: list[dict[str, Any]]) -> list[str]:
        """SUSPECT rule (e): training loss flat at the input variance (collapsed output)."""
        return flat_loss_flags(history, self.ad_rules, normalized=self.normalization != "none")


Task = KwsTask | AdTask
EXTRA_KEYS = ("float_test_pauc", "test_pauc_before", "test_pauc_after", "float_val_loss",
              "val_loss_before", "val_loss_after")   # AD only; summarized as "<key>_mean"


def run_point(
    cfg: SweepConfig, hw: HardwareConfig, spec: ModelSpec, task: Task,
    checkpoint: LoadedCheckpoint, seed: int, scheme: str, point: SweepPoint,
    rules: SuspectRules, device: torch.device, runs_root: Path | None, resume: bool = True,
    allow_other_commit: bool = False,
) -> dict[str, Any]:
    """Calibrate, evaluate, fine-tune and evaluate one (seed, scheme, point).

    Writes the run directory, or returns the metrics of an identical completed
    run (``resume``; the result then has ``resumed = True``).
    """
    effects = cfg.effects(point, hw)
    cache = task.cache
    input_clip = task.input_clip(hw)
    chip_seeds = list(hw.hw_effects.eval_noise_seeds())
    float_metrics = checkpoint.run_metrics
    first_epoch = task.first_epoch(float_metrics)
    float_metric = task.float_metric(float_metrics)
    clip_float, clip_statistic = clip_init_from_metrics(float_metrics,
                                                        hw.hw_effects.clip.percentile)
    calibration_batches = hw.hw_effects.clip.calibration_batches
    workload = load_workloads().get(spec.name)    # host steps; hw_model_from_run uses the same
    config = {
        "task": "sweep_point", "sweep": cfg.name, "sweep_file": cfg.source, "mode": cfg.mode,
        "model": spec.name, "scheme": scheme, "point": point.label,
        "workload": None if workload is None else dataclasses.asdict(workload),
        "varied_effect": point.effect, "varied_value": point.value,
        "effects": effects.to_dict(),
        "float_run": Path(cfg.float_runs[seed]).name, "checkpoint": checkpoint.provenance(),
        "clip_float_statistic": clip_float, "clip_float_statistic_name": clip_statistic,
        "clip_start": f"calibration pass: {calibration_batches} train batches of "
                      f"{hw.hw_effects.clip.calibration_batch_size} through the hardware model "
                      "(see metrics.json clips)",
        "input_clip": input_clip if effects.b_in is not None else None,
        "finetune": dataclasses.asdict(cfg.finetune), "finetune_epochs": cfg.finetune_epochs,
        "first_epoch": first_epoch, "eval_every_epoch": cfg.eval_every_epoch,
        "seeds": {"model_seed": seed, "finetune_seed": seed, "shuffle_generator_seed": seed,
                  "calibration_generator_seed": seed,
                  "training_noise": f"torch global generator, seeded with {seed} by set_seed",
                  "data_seed": task.data_seed, "eval_chip_seeds": chip_seeds},
        "seed": seed, "cache_key": cache.key, "device_config": dataclasses.asdict(hw.device),
        "hw_effects_config": hw.hw_effects.to_dict(),
        "suspect_rules": dataclasses.asdict(rules),
    }
    config.update(task.config_extra())
    run_name = f"{cfg.name}_{scheme}_{point.label}_s{seed}"
    config["config_hash"] = config_hash(config)
    if resume:
        done = find_completed(runs_root, run_name, config["config_hash"], allow_other_commit)
        if done is not None:
            return {**done, "resumed": True}
    run_dir = create_run_dir(run_name, config, seed, runs_root=runs_root,
                             env_extra={"device": str(device), "gpu_status_at_start": gpu_status()})
    log = get_logger(run_dir).info
    started = time.time()
    # fine-tune seed = model seed; clip start values from the hardware model itself
    model, generator, info = task.calibrated_model(checkpoint, spec, hw, scheme, effects, seed,
                                                   device)
    clip_start = info["clip_start"]

    def evaluate() -> dict[str, Any]:
        return task.evaluate(model, chip_seeds)

    def per_epoch(done: int) -> dict[str, Any]:
        result = evaluate()
        return {f"{p}_accuracy_chip_mean": _mean(result[f"{p}_accuracy"])
                for p in task.eval_parts} | {
            f"{p}_accuracy_per_chip": result[f"{p}_accuracy"] for p in task.eval_parts}

    def part_mean(result: dict[str, Any], part: str) -> float | None:
        return _mean(result[f"{part}_accuracy"]) if f"{part}_accuracy" in result else None

    before = evaluate()
    log(f"{scheme} {point.label} seed {seed}: calibrated clips "
        f"{[None if c is None else round(c, 3) for c in clip_start]} (float statistic "
        f"{[round(c, 3) for c in clip_float]}); before fine-tune test "
        f"{_mean(before['test_accuracy']):.4f} (float {float_metric['test']:.4f})")
    history = task.finetune(model, generator, first_epoch,
                            per_epoch if cfg.eval_every_epoch else None, log)
    after = evaluate()
    seconds = time.time() - started
    clips = [{"layer": s["layer"], "float_statistic": clip_float[i], "start": clip_start[i],
              "end": s["clip"],
              "ratio": None if not clip_start[i] else s["clip"] / clip_start[i]}
             for i, s in enumerate(model.summary())]
    suspect_before = layer_flags(before["val_layers"], rules)
    suspect = (layer_flags(after["val_layers"], rules) + clip_flags(clips, rules)
               + task.history_flags(history))
    metrics: dict[str, Any] = {
        "sweep": cfg.name, "scheme": scheme, "point": point.label, "seed": seed,
        "varied_effect": point.effect, "varied_value": point.value,
        "effects": effects.to_dict(),
        "float_test_accuracy": float_metric["test"],
        "float_val_accuracy": float_metric["val"],
        "chip_seeds": after["chip_seeds"], "finetune_epochs": cfg.finetune_epochs,
        "before_finetune": before, "after_finetune": after,
        "test_accuracy_before": _mean(before["test_accuracy"]),
        "test_accuracy_after": _mean(after["test_accuracy"]),
        "val_accuracy_before": part_mean(before, "val"),
        "val_accuracy_after": part_mean(after, "val"),
        "chip_std_test_after": _std(after["test_accuracy"]),
        "clips": clips, "layer_summary": model.summary(), "history": history,
        "suspect_before": suspect_before, "suspect": suspect, "seconds": seconds,
        "run_dir": run_dir.name,
        "git_commit": (run_dir / "git_commit").read_text().strip(),
    }
    metrics.update(task.extra_metrics(before, after, float_metrics))
    if model.equalization is not None:      # cross-layer equalization report (ranges before/after)
        metrics["weight_equalization"] = model.equalization
    if history:
        with (run_dir / "summary_curves.csv").open("w", newline="") as f:
            columns = [k for k in history[0] if not k.endswith("_per_chip")]
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(history)
    (run_dir / "checkpoints").mkdir()
    path = run_dir / "checkpoints" / "hw_finetuned.pt"
    torch.save(model.state_dict(), path)
    metrics[HASH_KEY] = {path.name: file_sha256(path)}
    metrics["complete"] = True
    write_metrics(run_dir, metrics)
    val_after = metrics["val_accuracy_after"]
    log(f"{scheme} {point.label} seed {seed}: after {cfg.finetune_epochs} epoch(s) test "
        f"{metrics['test_accuracy_after']:.4f}, val "
        f"{'–' if val_after is None else format(val_after, '.4f')}, "
        f"{seconds:.0f} s, suspect before: {suspect_before or 'no'}, after: {suspect or 'no'}")
    return metrics


def summarize(runs: list[dict[str, Any]], rules: SuspectRules) -> list[dict[str, Any]]:
    """One row per scheme × point from the per-run metrics (see module docstring)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        groups.setdefault((run["scheme"], run["point"]), []).append(run)
    rows: list[dict[str, Any]] = []
    for (scheme, label), group in groups.items():
        first = group[0]
        before = [r["test_accuracy_before"] for r in group]
        after = [r["test_accuracy_after"] for r in group]
        chip_stds = [r["chip_std_test_after"] for r in group if r["chip_std_test_after"] is not None]
        flags: list[str] = []
        flags_before: list[str] = []
        for r in group:
            flags += [f"seed {r['seed']}: {flag}" for flag in r["suspect"]]
            flags_before += [f"seed {r['seed']}: {flag}" for flag in r.get("suspect_before", [])]
        ratios = [c["ratio"] for r in group for c in r.get("clips", []) if c.get("ratio")]
        n_layers = len(first["after_finetune"]["val_layers"][0])
        scales = [_mean([r["after_finetune"]["val_layers"][0][i].get("w_scale_over_max", 1.0)
                         for r in group]) for i in range(n_layers)]
        rows.append({
            "scheme": scheme, "point": label, "effect": first["varied_effect"],
            "value": first["varied_value"],
            **{e: first["effects"][e] for e in ("b_out", "b_in", "b_w", "sigma")},
            "clip_mode": first["effects"].get("clip_mode"),
            "weight_range": first["effects"].get("weight_range"),
            "n_seeds": len(group), "n_chips": len(first["chip_seeds"]),
            "float_test": _mean([r["float_test_accuracy"] for r in group]),
            "test_before_mean": _mean(before), "test_before_std": _std(before),
            "test_after_mean": _mean(after), "test_after_std": _std(after),
            "drop_vs_float_before_pp": 100 * _mean(
                [r["float_test_accuracy"] - r["test_accuracy_before"] for r in group]),
            "drop_vs_float_after_pp": 100 * _mean(
                [r["float_test_accuracy"] - r["test_accuracy_after"] for r in group]),
            "chip_std_after_pp": 100 * _mean(chip_stds) if chip_stds else None,
            "val_after_mean": (None if first["val_accuracy_after"] is None
                               else _mean([r["val_accuracy_after"] for r in group])),
            **{f"{key}_mean": _mean([r[key] for r in group]) for key in EXTRA_KEYS if key in first},
            **({"test_pauc_after_std": _std([r["test_pauc_after"] for r in group])}
               if "test_pauc_after" in first else {}),
            "clamped_fraction": _mean([_worst_layer(r["after_finetune"]["val_layers"],
                                                    "clamped_fraction") for r in group]),
            "fraction_at_clip": _mean([_worst_layer(r["after_finetune"]["val_layers"],
                                                    "fraction_at_clip") for r in group]),
            "clip_ratio_max": max(ratios) if ratios else None,
            "w_scale_over_max": "/".join(f"{s:.3f}" for s in scales),
            "_flags": flags, "_flags_before": flags_before, "_effects": first["effects"],
        })
    for scheme in {r["scheme"] for r in rows}:
        index = [i for i, r in enumerate(rows) if r["scheme"] == scheme]
        points = [{"effect": rows[i]["effect"], "effects": rows[i]["_effects"],
                   "metric_mean": rows[i]["test_after_mean"],
                   "metric_std": rows[i]["test_after_std"]} for i in index]
        for local, extra in monotonic_flags(points, rules).items():
            rows[index[local]]["_flags"] += extra
        before = [{**p, "metric_mean": rows[i]["test_before_mean"],
                   "metric_std": rows[i]["test_before_std"]}
                  for p, i in zip(points, index, strict=True)]
        for local, extra in monotonic_flags(before, rules).items():
            rows[index[local]]["_flags_before"] += extra
    for row in rows:
        flags, flags_before = row.pop("_flags"), row.pop("_flags_before")
        row.pop("_effects")
        row["suspect_before"] = "SUSPECT: " + "; ".join(flags_before) if flags_before else ""
        row["suspect"] = "SUSPECT: " + "; ".join(flags) if flags else ""
    return rows


def _cell(value: Any, pct: bool = False) -> str:
    if value is None or value == "":
        return "–"
    if isinstance(value, float):
        return f"{100 * value:.2f}" if pct else f"{value:.4g}"
    return str(value)


def render_markdown(cfg: SweepConfig, rows: list[dict[str, Any]]) -> str:
    """Markdown copy of the summary table (accuracies in %, drops in pp).

    For an AD sweep the metric is the AUC × 100 (1 pp = 0.01 AUC) and a second
    table gives the partial AUC and the validation reconstruction loss.
    """
    ad = cfg.workload == "ad"
    unit = ("AUC × 100 (mean over machine IDs; 1 pp = 0.01 AUC)" if ad else "Accuracy in %")
    if ad and cfg.finetune_epoch_fraction != 1:
        unit = (f"A fine-tune epoch is a random {cfg.finetune_epoch_fraction:g} of the training "
                f"vectors. {unit}")
    lines = [f"# Sweep `{cfg.name}`", "",
             f"Model {cfg.model}, {len(cfg.seeds)} seed(s) {list(cfg.seeds)}, "
             f"{cfg.finetune_epochs} fine-tune epoch(s). {unit}, mean ± std across seeds of "
             "the per-seed chip mean; chip std = chip-to-chip std after fine-tuning (pp). "
             "'Before' = no fine-tuning, with calibrated clips (no-retraining robustness). "
             "Clip ratio = largest end / start clip over layers. Weight scale = w_absmax / max|W| "
             "per layer (L1/L2/...).", "",
             "| Scheme | Point | Float | Before | After | Drop before (pp) | Drop after (pp) | "
             "Chip std (pp) | Val after | Clamped cells | At clip | Clip ratio | Weight scale | "
             "SUSPECT before | SUSPECT after |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        def pm(mean: float, std: float | None) -> str:
            return f"{100 * mean:.2f}" + ("" if std is None else f" ± {100 * std:.2f}")
        lines.append(
            f"| {r['scheme']} | {r['point']} | {_cell(r['float_test'], True)} | "
            f"{pm(r['test_before_mean'], r['test_before_std'])} | "
            f"{pm(r['test_after_mean'], r['test_after_std'])} | "
            f"{r['drop_vs_float_before_pp']:.2f} | {r['drop_vs_float_after_pp']:.2f} | "
            f"{_cell(r['chip_std_after_pp'])} | {_cell(r['val_after_mean'], True)} | "
            f"{r['clamped_fraction']:.4f} | {r['fraction_at_clip']:.4f} | "
            f"{_cell(r['clip_ratio_max'])} | {r['w_scale_over_max']} | "
            f"{r['suspect_before'] or 'no'} | {r['suspect'] or 'no'} |")
    if ad:
        lines += ["", "## Partial AUC and validation loss", "",
                  "pAUC × 100 (FPR ≤ max_fpr, mean over machine IDs); validation loss = "
                  "reconstruction MSE on the validation clips (normal clips only).", "",
                  "| Scheme | Point | Float pAUC | pAUC before | pAUC after | Float val loss | "
                  "Val loss before | Val loss after |", "|---|---|---|---|---|---|---|---|"]
        for r in rows:
            std = r.get("test_pauc_after_std")
            lines.append(
                f"| {r['scheme']} | {r['point']} | {100 * r['float_test_pauc_mean']:.2f} | "
                f"{100 * r['test_pauc_before_mean']:.2f} | {100 * r['test_pauc_after_mean']:.2f}"
                + ("" if std is None else f" ± {100 * std:.2f}")
                + f" | {r['float_val_loss_mean']:.4f} | {r['val_loss_before_mean']:.4f} | "
                f"{r['val_loss_after_mean']:.4f} |")
    return "\n".join(lines) + "\n"


def plot_epoch_curves(runs: list[dict[str, Any]], path: Path) -> None:
    """Test and validation accuracy (chip mean, chip min–max band) after every fine-tune epoch.

    Epoch 0 is the model before fine-tuning. Only for sweeps with
    ``eval_every_epoch``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, part in zip(axes, ("test", "val"), strict=True):
        for run in runs:
            chips = [run["before_finetune"][f"{part}_accuracy"]] + [
                h[f"{part}_accuracy_per_chip"] for h in run["history"]]
            epochs = list(range(len(chips)))
            mean = [100 * _mean(c) for c in chips]
            line, = ax.plot(epochs, mean, marker="o", markersize=3,
                            label=f"{run['scheme']} {run['point']} s{run['seed']}")
            ax.fill_between(epochs, [100 * min(c) for c in chips], [100 * max(c) for c in chips],
                            color=line.get_color(), alpha=0.15)
        float_key = f"float_{part}_accuracy"
        ax.axhline(100 * _mean([r[float_key] for r in runs]), color="gray", linestyle=":",
                   label="float")
        ax.set_xlabel("fine-tune epochs")
        ax.set_title(part)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("accuracy (%), mean over chips")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_sweep(
    cfg: SweepConfig, hw: HardwareConfig, spec: ModelSpec, data_cfg: KwsConfig | AdConfig,
    rules: SuspectRules, device: torch.device, runs_root: Path | None = None, log: Log = print,
    resume: bool = True, allow_other_commit: bool = False,
    ad_rules: AdSuspectRules | None = None,
) -> Path:
    """Run every (seed, scheme, point) of ``cfg`` and write the summary run directory.

    ``data_cfg``: the KWS config for ``workload: kws`` sweeps, the AD config
    for ``workload: ad`` sweeps.
    """
    task: Task
    if cfg.workload == "ad":
        if not isinstance(data_cfg, AdConfig):
            raise TypeError("an 'ad' sweep needs the AD data config")
        cache = open_ad_cache(data_cfg)
        if cache is None:
            raise RuntimeError("the AD feature cache does not exist; run scripts/prepare_ad.py")
        checkpoints = {seed: load_float_run(cfg, seed, cache) for seed in cfg.seeds}
        task = AdTask(cfg, data_cfg, cache, spec, checkpoints[cfg.seeds[0]].run_metrics, device,
                      ad_rules)
    else:
        if not isinstance(data_cfg, KwsConfig):
            raise TypeError("a 'kws' sweep needs the KWS data config")
        cache = open_cache(data_cfg)
        if cache is None:
            raise RuntimeError("the KWS feature cache does not exist; run scripts/prepare_kws.py")
        checkpoints = {seed: load_float_run(cfg, seed, cache) for seed in cfg.seeds}  # fail early
        task = KwsTask(cfg, data_cfg, cache, device)
    for checkpoint in checkpoints.values():
        task.check_float_run(checkpoint)
    if cfg.eval_every_epoch and cfg.workload != "kws":
        raise RuntimeError("eval_every_epoch is implemented for KWS sweeps only")
    runs: list[dict[str, Any]] = []
    started = time.time()
    for seed in cfg.seeds:
        for scheme in cfg.schemes:
            for point in cfg.points:
                runs.append(run_point(cfg, hw, spec, task, checkpoints[seed], seed,
                                      scheme, point, rules, device, runs_root, resume,
                                      allow_other_commit))
                reused = " (reused a completed run)" if runs[-1].get("resumed") else ""
                log(f"[{len(runs)}/{cfg.n_runs}] {scheme} {point.label} seed {seed}{reused}, "
                    f"{time.time() - started:.0f} s elapsed")
    rows = summarize(runs, rules)
    config = {
        "task": "sweep_summary", "sweep": cfg.name, "sweep_file": cfg.source,
        "points": [dataclasses.asdict(p) for p in cfg.points], "schemes": list(cfg.schemes),
        "seeds": list(cfg.seeds), "finetune_epochs": cfg.finetune_epochs,
        "finetune": dataclasses.asdict(cfg.finetune),
        "float_runs": {s: c.provenance() for s, c in checkpoints.items()},
        "cache_key": cache.key, "runs": [r["run_dir"] for r in runs],
        "suspect_rules": dataclasses.asdict(rules),
    }
    if cfg.weight_equalization is not None:
        config["weight_equalization"] = cfg.weight_equalization
    config.update(task.config_extra())
    run_dir = create_run_dir(f"{cfg.name}_summary", config, seed=cfg.seeds[0], runs_root=runs_root,
                             env_extra={"device": str(device), "gpu_status_at_start": gpu_status()})
    with (run_dir / f"summary_{cfg.name}.csv").open("w", newline="") as f:
        extra = [k for k in rows[0] if k not in SUMMARY_COLUMNS]     # AD: pAUC, validation loss
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS + extra)
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / f"summary_{cfg.name}.md").write_text(render_markdown(cfg, rows))
    if cfg.mode == "one_at_a_time":
        for effect in swept_effects(rows):
            plot_effect(rows, effect, run_dir / "plots" / f"{task.metric}_vs_{effect}.png",
                        f"{cfg.model}: {METRIC_NAME[task.metric]} vs {effect} "
                        f"({len(cfg.seeds)} seed(s))", hw.accuracy_tolerance, metric=task.metric)
        (run_dir / "findings.md").write_text(render_findings(
            cfg.name, rows, hw.accuracy_tolerance, len(cfg.seeds), cfg.finetune_epochs,
            metric=task.metric))
    if cfg.eval_every_epoch and cfg.finetune_epochs:
        plot_epoch_curves(runs, run_dir / "plots" / "finetune_curves.png")
        with (run_dir / f"summary_{cfg.name}_epochs.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["scheme", "point", "seed", "epoch", "test_chip_mean", "test_chip_std",
                             "val_chip_mean", "val_chip_std", "train_loss"])
            for r in runs:
                steps = [(0, r["before_finetune"]["test_accuracy"],
                          r["before_finetune"]["val_accuracy"], "")] + [
                    (h["epoch"], h["test_accuracy_per_chip"], h["val_accuracy_per_chip"],
                     h["train_loss"]) for h in r["history"]]
                for epoch, test, val, loss in steps:
                    writer.writerow([r["scheme"], r["point"], r["seed"], epoch, _mean(test),
                                     _std(test), _mean(val), _std(val), loss])
    raw = [{k: r[k] for k in ("scheme", "point", "seed", "run_dir", "chip_seeds",
                              "float_test_accuracy", "float_val_accuracy", "suspect_before",
                              "suspect", "seconds")}
           | {"resumed": bool(r.get("resumed")),
              "git_commit": r.get("git_commit"), "git_dirty": r.get("git_dirty")}
           | {"test_before_per_chip": r["before_finetune"]["test_accuracy"],
              "test_after_per_chip": r["after_finetune"]["test_accuracy"],
              "val_before_per_chip": r["before_finetune"].get("val_accuracy"),
              "val_after_per_chip": r["after_finetune"].get("val_accuracy"),
              "clips": r["clips"]}
           | {f"{key}_{when}_per_chip": r[f"{when}_finetune"][key]      # AD only
              for key in ("test_pauc", "test_auc_per_id", "val_loss")
              for when in ("before", "after") if key in r["after_finetune"]} for r in runs]
    write_metrics(run_dir, {
        "sweep": cfg.name, "rows": rows, "raw": raw,
        **({"metric": task.metric} if task.metric != "accuracy" else {}),
        "n_suspect_rows": sum(bool(r["suspect"]) for r in rows),
        "n_suspect_rows_before": sum(bool(r["suspect_before"]) for r in rows),
        "n_resumed": sum(bool(r.get("resumed")) for r in runs),
        "n_resumed_from_other_commit": sum(bool(r.get("resumed_other_commit")) for r in runs),
        "resumed_from_other_commit": [r["run_dir"] for r in runs if r.get("resumed_other_commit")],
        "git_commits": sorted({str(r.get("git_commit")) for r in runs}),
        # a run reused from another commit never counts, even if it is the only run
        "all_runs_one_commit_and_clean": (len({r.get("git_commit") for r in runs}) == 1
                                          and not any(r.get("git_dirty") for r in runs)
                                          and not any(r.get("resumed_other_commit") for r in runs)),
        "seconds_total": time.time() - started,
        "seconds_per_run_mean": _mean([r["seconds"] for r in runs]),
    })
    log(f"summary: {run_dir}")
    return run_dir
