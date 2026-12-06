"""Float training loop and anomaly scoring for the autoencoder models.

Follows MLPerf Tiny ``anomaly_detection`` (``00_train.py``, ``01_test.py``):
the autoencoder is trained to reconstruct its 640-value input (MSE); the
anomaly score of a clip is the mean squared reconstruction error over all
values of all its vectors.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from ascim.utils.config import ConfigError

Log = Callable[[str], None]
_EVAL_BATCH = 16384


@dataclass(frozen=True)
class AdTrainConfig:
    """Contents of ``configs/train/ae_*_float.yaml``."""

    name: str
    model: str
    batchnorm: bool
    ad_config: str
    optimizer: str
    learning_rate: float
    adam_epsilon: float
    loss: str
    batch_size: int
    epochs: int
    shuffle: bool
    weight_init: str
    bn_momentum: float
    bn_epsilon: float
    checkpoint: str
    max_fpr: float
    device: str
    data_device: str


def load_ad_train_config(path: Path | str) -> AdTrainConfig:
    """Load and validate an autoencoder float-training config."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    fields = set(AdTrainConfig.__dataclass_fields__)
    if not isinstance(raw, dict) or set(raw) != fields:
        raise ConfigError(f"{path.name}: expected exactly the keys {sorted(fields)}")
    cfg = AdTrainConfig(**raw)
    checks = [
        (cfg.optimizer == "adam", "optimizer: only 'adam' is implemented"),
        (cfg.loss == "mean_squared_error", "loss: only 'mean_squared_error' is implemented"),
        (cfg.checkpoint == "last_epoch", "checkpoint: only 'last_epoch' is implemented"),
        (cfg.weight_init == "glorot_uniform", "weight_init: only 'glorot_uniform' is implemented"),
        (cfg.batch_size > 0 and cfg.epochs > 0, "batch_size and epochs must be > 0"),
        (cfg.learning_rate > 0 and cfg.adam_epsilon > 0,
         "learning_rate and adam_epsilon must be > 0"),
        (0 <= cfg.bn_momentum < 1 and cfg.bn_epsilon > 0,
         "bn_momentum must be in [0, 1) and bn_epsilon > 0"),
        (0 < cfg.max_fpr <= 1, "max_fpr must be in (0, 1]"),
        (isinstance(cfg.batchnorm, bool) and isinstance(cfg.shuffle, bool),
         "batchnorm and shuffle must be true or false"),
        (cfg.data_device in ("model", "cpu"), "data_device must be 'model' or 'cpu'"),
    ]
    for ok, message in checks:
        if not ok:
            raise ConfigError(f"{path.name}: {message}")
    return cfg


def keras_defaults(model: nn.Module, cfg: AdTrainConfig) -> nn.Module:
    """Give ``model`` the Keras layer defaults of the reference, in place.

    ``Linear``: Glorot-uniform weights, zero biases. ``BatchNorm1d``: momentum
    and epsilon of the config (Keras momentum m is torch momentum 1 − m).
    Draws from the global torch generator, so call it after ``set_seed``.
    """
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm1d):
            module.momentum = 1.0 - cfg.bn_momentum
            module.eps = cfg.bn_epsilon
    return model


def gather_vectors(windows: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """Feature vectors ``index`` (clip · V + t) from ``windows`` ``[N, V, n_mels, frames]``.

    ``windows`` is ``frames.unfold(1, n, 1)``, a view of the per-clip log-mel
    frames, so the vectors are never stored expanded. Returns
    ``[len(index), frames · n_mels]`` with index = frame · n_mels + mel.
    """
    per_clip = windows.shape[1]
    picked = windows[index // per_clip, index % per_clip]
    return picked.transpose(1, 2).reshape(index.numel(), -1)


@torch.no_grad()
def vector_errors(model: nn.Module, frames: torch.Tensor, frames_per_vector: int,
                  device: torch.device) -> torch.Tensor:
    """Mean squared reconstruction error of every vector, ``[clips, V]`` float64 on the CPU.

    ``frames``: ``[clips, T, n_mels]``. The model runs in eval mode.
    """
    model.eval()
    windows = frames.unfold(1, frames_per_vector, 1)
    total = windows.shape[0] * windows.shape[1]
    out = []
    for begin in range(0, total, _EVAL_BATCH):
        index = torch.arange(begin, min(begin + _EVAL_BATCH, total), device=frames.device)
        x = gather_vectors(windows, index).to(device)
        out.append(((x - model(x)).double() ** 2).mean(dim=1).cpu())
    return torch.cat(out).reshape(windows.shape[0], windows.shape[1])


def clip_scores(model: nn.Module, frames: torch.Tensor, frames_per_vector: int,
                device: torch.device) -> torch.Tensor:
    """Anomaly score per clip: the mean of its vectors' errors (``01_test.py``)."""
    return vector_errors(model, frames, frames_per_vector, device).mean(dim=1)


def train_autoencoder(
    model: nn.Module,
    train_frames: torch.Tensor,
    val_frames: torch.Tensor,
    frames_per_vector: int,
    cfg: AdTrainConfig,
    generator: torch.Generator,
    device: torch.device,
    epochs: int | None = None,
    log: Log = lambda message: None,
) -> list[dict[str, Any]]:
    """Train ``model`` in place to reconstruct the training vectors; return the history.

    ``train_frames`` / ``val_frames``: ``[clips, T, n_mels]`` (already
    normalized). ``generator`` (from :func:`ascim.utils.seeding.set_seed`)
    drives the shuffling. The weights after the last epoch are kept. Per
    epoch the history has the training loss (mean over the epoch's batches,
    train mode), the validation loss (eval mode) and the time in seconds.
    """
    epochs = cfg.epochs if epochs is None else epochs
    data_device = device if cfg.data_device == "model" else torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=cfg.adam_epsilon)
    loss_fn = nn.MSELoss()
    pin = data_device.type == "cpu" and device.type == "cuda"   # pinned host batches
    windows = train_frames.to(data_device).unfold(1, frames_per_vector, 1)
    val_frames = val_frames.to(data_device)
    n = windows.shape[0] * windows.shape[1]
    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        started = time.time()
        model.train()
        order = (torch.randperm(n, generator=generator) if cfg.shuffle
                 else torch.arange(n)).to(data_device)
        loss_sum = torch.zeros((), device=device, dtype=torch.float64)
        for begin in range(0, n, cfg.batch_size):
            index = order[begin: begin + cfg.batch_size]
            x = gather_vectors(windows, index)
            x = x.pin_memory().to(device, non_blocking=True) if pin else x.to(device)
            loss = loss_fn(model(x), x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().double() * index.numel()
        train_seconds = time.time() - started
        val_loss = (float(vector_errors(model, val_frames, frames_per_vector, device).mean())
                    if val_frames.shape[0] else float("nan"))
        entry = {"epoch": epoch, "train_loss": float(loss_sum) / n, "val_loss": val_loss,
                 "train_seconds": train_seconds, "seconds": time.time() - started}
        history.append(entry)
        log(f"epoch {epoch:3d} train loss {entry['train_loss']:.5f} | val loss "
            f"{val_loss:.5f} | {entry['seconds']:.1f} s")
    return history
