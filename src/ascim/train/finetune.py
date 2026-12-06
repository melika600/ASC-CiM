"""Hardware-aware fine-tuning and chip evaluation.

How the fine-tuning works:

- The trainable parameters are the latent float weights and biases of the
  crossbar layers. The cells see their quantized, noisy version; gradients
  reach the latent weights through straight-through estimators (level
  quantizer, output quantizer).
- ``w_absmax`` of every layer is recomputed from the current latent weights
  on every training forward pass (detached) and frozen for evaluation.
- Cell noise is resampled on every training forward pass at the point's σ.
  Evaluation uses the fixed chip instances (``hardware.yaml`` seeds), which
  training never sees.
- Output clips start from a calibration pass through the hardware model
  itself (:func:`calibrate_clips`: all effects on, training noise on, no
  gradient), follow their EMA during training and are frozen for evaluation.
- Adam, cosine learning-rate decay from ``lr`` to ``lr_end`` over all
  fine-tune steps, last-epoch weights. Validation is reported, never used for
  selection. Because of the schedule, epoch k of an N-epoch fine-tune is not
  a k-epoch fine-tune.
- The fine-tune continues the augmented-copy index of the float training:
  fine-tune epoch ``f`` trains on copy ``1 + ((first_epoch + f) mod K)``.

Autoencoders (anomaly detection) use the same scheme with the
reconstruction loss: :func:`finetune_autoencoder` (MSE against the
un-quantized input; a fine-tune epoch may be a seeded random fraction of the
training vectors, redrawn every epoch) and
:func:`evaluate_autoencoder_chips` (AUC and partial AUC per machine ID from
the clip scores, per chip).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from ascim.hw.model import HwMLP
from ascim.train.ad_loop import gather_vectors, vector_errors
from ascim.train.metrics import auc_per_machine

Log = Callable[[str], None]
Part = tuple[torch.Tensor, torch.Tensor]
LAYER_KEYS = ("layer", "clip", "output_std", "fraction_at_clip", "clamped_fraction", "w_absmax",
              "w_scale_over_max")


@dataclass(frozen=True)
class FinetuneConfig:
    """Optimizer settings of the hardware-aware fine-tune."""

    optimizer: str
    lr: float
    batch_size: int
    checkpoint: str
    schedule: str = "cosine"
    lr_end: float = 1e-6

    def __post_init__(self) -> None:
        if self.optimizer != "adam":
            raise ValueError("finetune.optimizer: only 'adam' is implemented")
        if self.checkpoint != "last":
            raise ValueError("finetune.checkpoint: only 'last' is implemented")
        if self.schedule not in ("cosine", "constant"):
            raise ValueError("finetune.schedule must be 'cosine' or 'constant'")
        if self.lr <= 0 or self.batch_size <= 0:
            raise ValueError("finetune.lr and finetune.batch_size must be > 0")
        if not 0 < self.lr_end <= self.lr:
            raise ValueError("finetune.lr_end must be in (0, lr]")

    def learning_rate(self, step: int, total_steps: int) -> float:
        """Learning rate of optimizer step ``step`` (0-based) out of ``total_steps``.

        Cosine: ``lr`` at the first step, ``lr_end`` at the last one.
        """
        if self.schedule == "constant" or total_steps <= 1:
            return self.lr
        progress = step / (total_steps - 1)
        return self.lr_end + 0.5 * (self.lr - self.lr_end) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def calibrate_clips(model: HwMLP, x: torch.Tensor, batch_size: int, n_batches: int,
                    generator: torch.Generator) -> list[float | None]:
    """Set the start value of every output clip from the hardware model itself.

    Runs ``n_batches`` random train batches through the model in training
    mode (all effects on, cell noise resampled per batch, ``w_absmax``
    refreshed) without gradients. Every output quantizer takes the average of
    its per-batch clip statistic. Returns the calibrated clip per layer
    (``None`` for a layer without an output quantizer).
    """
    quantizers = [layer.out_quant for layer in model.layers]
    was_training = model.training
    model.train()
    for q in quantizers:
        if q is not None:
            q.start_calibration()
    order = torch.randperm(x.shape[0], generator=generator).to(x.device)
    for i in range(n_batches):
        index = order[(i * batch_size) % x.shape[0]:][:batch_size]
        model(x[index])
    for q in quantizers:
        if q is not None:
            q.finish_calibration()
    model.train(was_training)
    return [None if q is None else float(q.clip) for q in quantizers]


@torch.no_grad()
def evaluate_chips(model: HwMLP, parts: dict[str, Part], chip_seeds: list[int]) -> dict[str, Any]:
    """Accuracy of ``model`` on every part for every fixed chip instance.

    Without cell noise there is one instance (``chip_seeds == [None]`` in the
    result). Each part is evaluated in one batch, so the per-layer statistics
    (output std, fraction at the clip limits, clamped cell fraction) cover the
    whole part.

    Returns ``{"chip_seeds", "<part>_accuracy": [per chip], "<part>_layers":
    [per chip: per-layer statistics]}``.
    """
    was_training = model.training
    model.eval()
    chips: list[int | None] = list(chip_seeds) if model.effects.noisy else [None]
    out: dict[str, Any] = {"chip_seeds": chips}
    for name, (x, y) in parts.items():
        accuracies, layers = [], []
        for chip in chips:
            model.set_chip(chip)
            logits = model(x)
            accuracies.append(float((logits.argmax(dim=1) == y).float().mean()))
            layers.append([{k: s[k] for k in LAYER_KEYS} for s in model.summary()])
        out[f"{name}_accuracy"] = accuracies
        out[f"{name}_layers"] = layers
    model.set_chip(None)
    model.train(was_training)
    return out


def finetune(
    model: HwMLP,
    get_part: Callable[[str], Part],
    train_part: Callable[[int], str],
    cfg: FinetuneConfig,
    generator: torch.Generator,
    epochs: int,
    first_epoch: int = 0,
    on_epoch: Callable[[int], dict[str, Any]] | None = None,
    log: Log = lambda message: None,
) -> list[dict[str, Any]]:
    """Fine-tune ``model`` in place for ``epochs`` epochs; return one entry per epoch.

    Args:
        get_part: returns ``(features, labels)`` of a cache part, on the device.
        train_part: maps an epoch index to the train part name
            (``KwsCache.train_part``).
        generator: drives the shuffling (from ``set_seed``); the training
            noise uses torch's global generator, which ``set_seed`` also seeds.
        first_epoch: number of epochs the float training ran, so the
            augmented-copy index continues.
        on_epoch: called after every epoch with the number of epochs done;
            its result is merged into the history entry (per-epoch evaluation).
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()
    history: list[dict[str, Any]] = []
    step, total_steps = 0, 0
    for epoch in range(epochs):
        part = train_part(first_epoch + epoch)
        x, y = get_part(part)
        if epoch == 0:
            total_steps = epochs * math.ceil(x.shape[0] / cfg.batch_size)
        model.train()
        order = torch.randperm(x.shape[0], generator=generator).to(x.device)
        loss_sum, correct = 0.0, 0
        for begin in range(0, x.shape[0], cfg.batch_size):
            index = order[begin: begin + cfg.batch_size]
            rate = cfg.learning_rate(step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            step += 1
            logits = model(x[index])
            loss = loss_fn(logits, y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * index.numel()
            correct += int((logits.argmax(dim=1) == y[index]).sum())
        entry: dict[str, Any] = {
            "epoch": epoch + 1, "lr": rate, "train_part": part,
            "train_loss": loss_sum / x.shape[0], "train_accuracy": correct / x.shape[0],
        }
        if on_epoch is not None:
            entry.update(on_epoch(epoch + 1))
        history.append(entry)
        log(f"fine-tune epoch {epoch + 1}/{epochs} ({part}) train loss {entry['train_loss']:.4f} "
            f"acc {entry['train_accuracy']:.4f}")
    model.eval()
    return history


@torch.no_grad()
def evaluate_autoencoder_chips(
    model: HwMLP,
    test_frames: torch.Tensor,
    labels: np.ndarray,
    machine_ids: np.ndarray,
    val_frames: torch.Tensor,
    statistics_vectors: torch.Tensor,
    frames_per_vector: int,
    chip_seeds: list[int],
    max_fpr: float,
) -> dict[str, Any]:
    """AUC of an autoencoder ``model`` on the test clips for every fixed chip instance.

    Per chip: clip scores of the test set (mean squared reconstruction error
    against the un-quantized input) → AUC and partial AUC per machine ID →
    mean over IDs; the reconstruction loss on the validation clips (normal
    clips only, so there is no validation AUC); and the per-layer statistics
    of one batch, ``statistics_vectors``.

    Returns ``{"chip_seeds", "test_accuracy": [mean AUC per chip] (the sweep
    metric slot), "test_pauc", "test_auc_per_id", "val_loss", "val_layers"}``.
    """
    was_training = model.training
    model.eval()
    device = statistics_vectors.device
    chips: list[int | None] = list(chip_seeds) if model.effects.noisy else [None]
    out: dict[str, Any] = {"chip_seeds": chips, "test_accuracy": [], "test_pauc": [],
                           "test_auc_per_id": [], "val_loss": [], "val_layers": []}
    for chip in chips:
        model.set_chip(chip)
        scores = vector_errors(model, test_frames, frames_per_vector, device).mean(dim=1).numpy()
        per_id = auc_per_machine(labels, scores, machine_ids, max_fpr)
        out["test_accuracy"].append(sum(r["auc"] for r in per_id.values()) / len(per_id))
        out["test_pauc"].append(sum(r["pauc"] for r in per_id.values()) / len(per_id))
        out["test_auc_per_id"].append({str(i): r["auc"] for i, r in per_id.items()})
        out["val_loss"].append(
            float(vector_errors(model, val_frames, frames_per_vector, device).mean()))
        model(statistics_vectors)
        out["val_layers"].append([{k: s[k] for k in LAYER_KEYS} for s in model.summary()])
    model.set_chip(None)
    model.train(was_training)
    return out


def finetune_autoencoder(
    model: HwMLP,
    windows: torch.Tensor,
    cfg: FinetuneConfig,
    generator: torch.Generator,
    epochs: int,
    epoch_fraction: float = 1.0,
    on_epoch: Callable[[int], dict[str, Any]] | None = None,
    log: Log = lambda message: None,
) -> list[dict[str, Any]]:
    """Fine-tune an autoencoder ``model`` in place; return one entry per epoch.

    Args:
        windows: training vectors as the view ``frames.unfold(1, n, 1)``
            (``[clips, V, n_mels, n]``), on the device.
        generator: drives the choice and order of the vectors (from
            ``set_seed``); the training noise uses torch's global generator.
        epoch_fraction: a fine-tune epoch is this fraction of the training
            vectors, drawn at random without replacement, a new draw every
            epoch (1.0 = all vectors, shuffled).

    Loss: MSE between the output and the un-quantized input. Learning-rate
    schedule over all steps, last-epoch weights, as :func:`finetune`.
    """
    if not 0 < epoch_fraction <= 1:
        raise ValueError(f"epoch_fraction must be in (0, 1], got {epoch_fraction}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    n = windows.shape[0] * windows.shape[1]
    per_epoch = n if epoch_fraction == 1 else max(1, int(round(n * epoch_fraction)))
    total_steps = epochs * math.ceil(per_epoch / cfg.batch_size)
    history: list[dict[str, Any]] = []
    step = 0
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n, generator=generator)[:per_epoch].to(windows.device)
        loss_sum = torch.zeros((), device=windows.device, dtype=torch.float64)
        for begin in range(0, per_epoch, cfg.batch_size):
            index = order[begin: begin + cfg.batch_size]
            rate = cfg.learning_rate(step, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            step += 1
            x = gather_vectors(windows, index)
            loss = loss_fn(model(x), x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().double() * index.numel()
        entry: dict[str, Any] = {"epoch": epoch + 1, "lr": rate, "n_vectors": per_epoch,
                                 "train_loss": float(loss_sum) / per_epoch}
        if on_epoch is not None:
            entry.update(on_epoch(epoch + 1))
        history.append(entry)
        log(f"fine-tune epoch {epoch + 1}/{epochs} ({per_epoch} vectors) train loss "
            f"{entry['train_loss']:.5f}")
    model.eval()
    return history
