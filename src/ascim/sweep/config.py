"""Loader for ``configs/sweeps/*.yaml`` and the expansion of a sweep into points."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ascim.hw.effects import HwEffects
from ascim.train.finetune import FinetuneConfig
from ascim.utils.config import (
    CLIP_MODES,
    WEIGHT_EQUALIZATION_MODES,
    WEIGHT_RANGE_MODES,
    ConfigError,
    HardwareConfig,
)
from ascim.utils.provenance import REPO_ROOT

EFFECTS = ("b_out", "b_in", "b_w", "sigma")
# design options a point may override (ablations); values are names, not numbers
OPTIONS = {"clip_mode": CLIP_MODES, "weight_range": WEIGHT_RANGE_MODES}
MODES = ("one_at_a_time", "points")
_REQUIRED = {"model", "schemes", "mode", "seeds", "float_runs", "finetune_epochs", "finetune",
             "name"}
_OPTIONAL = {"effects", "points", "eval_every_epoch", "workload", "finetune_epoch_fraction",
             "weight_equalization"}
WORKLOADS = ("kws", "ad")


@dataclass(frozen=True)
class SweepPoint:
    """One operating point.

    ``effect`` / ``value`` name the effect varied away from the defaults
    (``None`` for the default point and for explicit points); ``overrides``
    are the effect values and design options (``clip_mode``, ``weight_range``)
    that differ from the ``hardware.yaml`` defaults.
    """

    label: str
    effect: str | None
    value: float | int | None
    overrides: tuple[tuple[str, float | int | str], ...]

    def effects(self, hw: HardwareConfig) -> HwEffects:
        """The full operating point."""
        return HwEffects.from_defaults(hw, **dict(self.overrides))


@dataclass(frozen=True)
class SweepConfig:
    """Contents of a sweep file, with the points expanded."""

    name: str
    model: str
    schemes: tuple[str, ...]
    mode: str
    points: tuple[SweepPoint, ...]
    seeds: tuple[int, ...]
    float_runs: dict[int, Path]
    finetune_epochs: int
    finetune: FinetuneConfig
    eval_every_epoch: bool
    source: str
    workload: str = "kws"                 # "kws" (accuracy) or "ad" (autoencoder, AUC)
    finetune_epoch_fraction: float = 1.0  # ad only: fraction of the training vectors per epoch
    weight_equalization: str | None = None   # "none" | "cle" for every point; None: hardware.yaml

    def effects(self, point: SweepPoint, hw: HardwareConfig) -> HwEffects:
        """The full operating point of ``point`` in this sweep."""
        effects = point.effects(hw)
        if self.weight_equalization is None:
            return effects
        return dataclasses.replace(effects, weight_equalization=self.weight_equalization)

    @property
    def n_runs(self) -> int:
        """Number of fine-tune runs: seeds × schemes × points."""
        return len(self.seeds) * len(self.schemes) * len(self.points)


def _label(overrides: dict[str, Any]) -> str:
    return "_".join(str(v) if isinstance(v, str) else f"{k}{v:g}"
                    for k, v in overrides.items()) or "default"


def _value(effect: str, value: Any, where: str) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}: {effect}: expected a number, got {value!r}")
    if effect == "sigma":
        return float(value)
    if value != int(value):
        raise ConfigError(f"{where}: {effect}: expected an integer, got {value!r}")
    return int(value)


def expand_one_at_a_time(effects: dict[str, list[Any]], hw: HardwareConfig,
                         where: str = "sweep") -> tuple[SweepPoint, ...]:
    """Default point first, then every non-default value of every effect.

    One effect varies, the others stay at the ``hardware.yaml`` defaults. The
    default point is shared by all effects and appears once.
    """
    defaults = hw.hw_effects.defaults
    points = [SweepPoint("default", None, None, ())]
    for effect, values in effects.items():
        if effect not in EFFECTS:
            raise ConfigError(f"{where}: unknown effect {effect!r}; known: {list(EFFECTS)}")
        for raw in values:
            value = _value(effect, raw, where)
            if value == getattr(defaults, effect):
                continue
            point = SweepPoint(_label({effect: value}), effect, value, ((effect, value),))
            if point not in points:
                points.append(point)
    return tuple(points)


def load_sweep_config(path: Path | str, hw: HardwareConfig) -> SweepConfig:
    """Load and validate a sweep file."""
    path = Path(path)
    w = path.name
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict) or not _REQUIRED <= set(raw) or set(raw) - _REQUIRED - _OPTIONAL:
        raise ConfigError(f"{w}: required keys {sorted(_REQUIRED)}, optional {sorted(_OPTIONAL)}; "
                          f"got {sorted(raw) if isinstance(raw, dict) else raw!r}")
    if raw["mode"] not in MODES:
        raise ConfigError(f"{w}: mode must be one of {list(MODES)}")
    schemes = tuple(raw["schemes"])
    for scheme in schemes:
        hw.scheme(scheme)
    if raw["mode"] == "one_at_a_time":
        effects = raw.get("effects")
        if effects == "from_hardware_yaml":
            sv = hw.hw_effects.sweep_values
            effects = {e: list(getattr(sv, e)) for e in ("b_out", "sigma", "b_w", "b_in")}
        if not isinstance(effects, dict) or "points" in raw:
            raise ConfigError(f"{w}: mode one_at_a_time needs 'effects' (a mapping or "
                              "from_hardware_yaml) and no 'points'")
        points = expand_one_at_a_time(effects, hw, w)
    else:
        listed = raw.get("points")
        if not isinstance(listed, list) or not listed or "effects" in raw:
            raise ConfigError(f"{w}: mode points needs a non-empty 'points' list and no 'effects'")
        built = []
        for item in listed:
            if not isinstance(item, dict) or set(item) - set(EFFECTS) - set(OPTIONS):
                raise ConfigError(f"{w}: points: each point maps effects {list(EFFECTS)} and "
                                  f"options {list(OPTIONS)} to values")
            overrides = {}
            for key, value in item.items():
                if key in OPTIONS:
                    if value not in OPTIONS[key]:
                        raise ConfigError(f"{w}: points: {key} must be one of {list(OPTIONS[key])}")
                    overrides[key] = value
                else:
                    overrides[key] = _value(key, value, w)
            built.append(SweepPoint(_label(overrides), None, None, tuple(overrides.items())))
        if len(set(built)) != len(built):
            raise ConfigError(f"{w}: points: duplicate point")
        points = tuple(built)
    for point in points:
        try:
            point.effects(hw)
        except ValueError as err:
            raise ConfigError(f"{w}: point {point.label}: {err}") from None
    seeds = tuple(raw["seeds"])
    runs = raw["float_runs"]
    if (not seeds or len(set(seeds)) != len(seeds)
            or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)):
        raise ConfigError(f"{w}: seeds must be a non-empty list of distinct integers")
    if not isinstance(runs, dict) or not set(seeds) <= set(runs):
        raise ConfigError(f"{w}: float_runs must name a float run directory for every seed {list(seeds)}")
    epochs = raw["finetune_epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0:
        raise ConfigError(f"{w}: finetune_epochs must be an integer >= 0")
    ft = raw["finetune"]
    keys = {"optimizer", "lr", "lr_end", "schedule", "batch_size", "checkpoint"}
    if not isinstance(ft, dict) or set(ft) != keys:
        raise ConfigError(f"{w}: finetune needs exactly {sorted(keys)}")
    try:
        finetune = FinetuneConfig(ft["optimizer"], float(ft["lr"]), int(ft["batch_size"]),
                                  ft["checkpoint"], ft["schedule"], float(ft["lr_end"]))
    except ValueError as err:
        raise ConfigError(f"{w}: {err}") from None

    workload = raw.get("workload", "kws")
    fraction = raw.get("finetune_epoch_fraction", 1.0)
    if workload not in WORKLOADS:
        raise ConfigError(f"{w}: workload must be one of {list(WORKLOADS)}")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction <= 1:
        raise ConfigError(f"{w}: finetune_epoch_fraction must be in (0, 1]")
    equalization = raw.get("weight_equalization")
    if equalization is not None and equalization not in WEIGHT_EQUALIZATION_MODES:
        raise ConfigError(f"{w}: weight_equalization must be one of "
                          f"{list(WEIGHT_EQUALIZATION_MODES)}")
    if workload != "ad" and fraction != 1:
        raise ConfigError(f"{w}: finetune_epoch_fraction is for workload 'ad' only")

    def resolve(run: Any) -> Path:
        run = Path(str(run))
        return run if run.is_absolute() else REPO_ROOT / run

    return SweepConfig(
        name=str(raw["name"]), model=str(raw["model"]), schemes=schemes, mode=raw["mode"],
        points=points, seeds=seeds, float_runs={s: resolve(runs[s]) for s in seeds},
        finetune_epochs=epochs, finetune=finetune,
        eval_every_epoch=bool(raw.get("eval_every_epoch", False)), source=str(path),
        workload=workload, finetune_epoch_fraction=float(fraction),
        weight_equalization=equalization,
    )
