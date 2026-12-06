"""Float training loop for the fully connected KWS models."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

from ascim.data.kws_cache import KwsCache
from ascim.train.metrics import accuracy
from ascim.utils.config import ConfigError

Log = Callable[[str], None]
_EVAL_BATCH = 4096


@dataclass(frozen=True)
class TrainConfig:
    """Contents of ``configs/train/*.yaml``."""

    name: str
    model: str
    batchnorm: bool
    kws_config: str
    optimizer: str
    batch_size: int
    epochs: int
    lr_schedule: tuple[tuple[int, float], ...]
    weight_decay: float
    checkpoint: str
    device: str

    def learning_rate(self, epoch: int) -> float:
        """Learning rate of ``epoch`` (0-based): the last schedule step at or before it."""
        rate = self.lr_schedule[0][1]
        for first_epoch, value in self.lr_schedule:
            if epoch >= first_epoch:
                rate = value
        return rate


def load_train_config(path: Path | str) -> TrainConfig:
    """Load and validate a float-training config."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    fields = set(TrainConfig.__dataclass_fields__)
    if not isinstance(raw, dict) or set(raw) != fields:
        raise ConfigError(f"{path.name}: expected exactly the keys {sorted(fields)}")
    schedule = tuple((int(e), float(lr)) for e, lr in raw["lr_schedule"])
    cfg = TrainConfig(**{**raw, "lr_schedule": schedule})
    checks = [
        (cfg.optimizer == "adam", "optimizer: only 'adam' is implemented"),
        (cfg.checkpoint == "best_val", "checkpoint: only 'best_val' is implemented"),
        (cfg.batch_size > 0 and cfg.epochs > 0, "batch_size and epochs must be > 0"),
        (bool(schedule) and schedule[0][0] == 0 and all(lr > 0 for _, lr in schedule)
         and [e for e, _ in schedule] == sorted({e for e, _ in schedule}),
         "lr_schedule must start at epoch 0 with increasing epochs and positive rates"),
        (cfg.weight_decay >= 0, "weight_decay must be >= 0"),
        (isinstance(cfg.batchnorm, bool), "batchnorm must be true or false"),
    ]
    for ok, message in checks:
        if not ok:
            raise ConfigError(f"{path.name}: {message}")
    return cfg


def resolve_device(name: str) -> torch.device:
    """``cuda`` if requested and available, else ``cpu``."""
    if name.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def flat_part(cache: KwsCache, part: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized features of ``part`` flattened to ``[N, frames × n_mfcc]``, and labels."""
    data = cache.load(part, normalize=True)
    return data.features.flatten(1).to(device), data.labels.to(device)


@torch.no_grad()
def predict(model: nn.Module, features: torch.Tensor) -> torch.Tensor:
    """Logits of ``features`` in eval mode."""
    model.eval()
    return torch.cat([model(features[i: i + _EVAL_BATCH])
                      for i in range(0, features.shape[0], _EVAL_BATCH)])


@dataclass
class TrainResult:
    """Outcome of :func:`train_float`."""

    model: nn.Module                # weights of the best-validation epoch (with BatchNorm)
    history: list[dict[str, Any]]   # one entry per epoch
    best_epoch: int
    best_val_accuracy: float


def train_float(
    model: nn.Module,
    cache: KwsCache,
    cfg: TrainConfig,
    generator: torch.Generator,
    device: torch.device,
    epochs: int | None = None,
    log: Log = lambda message: None,
) -> TrainResult:
    """Train ``model`` on the cached KWS features and keep the best-validation epoch.

    Epoch ``e`` trains on augmented copy ``1 + (e mod K)`` of the train set.
    ``generator`` (from :func:`ascim.utils.seeding.set_seed`) drives the
    shuffling, so a seed fully determines the run.
    """
    epochs = cfg.epochs if epochs is None else epochs
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate(0),
                                 weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    val_x, val_y = flat_part(cache, "val", device)
    parts: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    history: list[dict[str, Any]] = []
    best_state, best_epoch, best_val = None, -1, -1.0
    for epoch in range(epochs):
        part = cache.train_part(epoch)
        if part not in parts:
            parts[part] = flat_part(cache, part, device)
        x, y = parts[part]
        rate = cfg.learning_rate(epoch)
        for group in optimizer.param_groups:
            group["lr"] = rate
        model.train()
        order = torch.randperm(x.shape[0], generator=generator).to(device)
        loss_sum, correct = 0.0, 0
        for begin in range(0, x.shape[0], cfg.batch_size):
            index = order[begin: begin + cfg.batch_size]
            logits = model(x[index])
            loss = loss_fn(logits, y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * index.numel()
            correct += int((logits.argmax(dim=1) == y[index]).sum())
        val_logits = predict(model, val_x)
        entry = {
            "epoch": epoch, "lr": rate, "train_part": part,
            "train_loss": loss_sum / x.shape[0], "train_accuracy": correct / x.shape[0],
            "val_loss": float(loss_fn(val_logits, val_y)),
            "val_accuracy": accuracy(val_logits, val_y),
        }
        history.append(entry)
        if entry["val_accuracy"] > best_val:
            best_val, best_epoch = entry["val_accuracy"], epoch
            best_state = copy.deepcopy(model.state_dict())
        log(f"epoch {epoch:2d} lr {rate:.0e} train loss {entry['train_loss']:.4f} "
            f"acc {entry['train_accuracy']:.4f} | val loss {entry['val_loss']:.4f} "
            f"acc {entry['val_accuracy']:.4f}")
    assert best_state is not None
    model.load_state_dict(best_state)
    return TrainResult(model, history, best_epoch, best_val)
