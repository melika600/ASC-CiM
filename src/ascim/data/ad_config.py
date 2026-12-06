"""Typed loader for ``configs/ad.yaml`` (anomaly-detection data pipeline)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ascim.data.kws_config import _section
from ascim.data.kws_config import data_root as _data_root
from ascim.data.logmel import LogMelConfig
from ascim.utils.config import CONFIG_DIR, ConfigError

AD_CONFIG_PATH = CONFIG_DIR / "ad.yaml"
NORMALIZATION_MODES = ("per_mel_bin", "global", "none")


@dataclass(frozen=True)
class AdDatasetConfig:
    """Where the data is and which machine IDs are used."""

    root_env: str
    directory: str
    machine_type: str
    dev_url: str
    additional_train_url: str
    train_ids: tuple[int, ...]
    test_ids: tuple[int, ...]

    @property
    def archives(self) -> tuple[tuple[str, str], ...]:
        """``(name, url)`` of the archives, in extraction order."""
        return (("dev", self.dev_url), ("additional_train", self.additional_train_url))


@dataclass(frozen=True)
class AdAudioConfig:
    """Clip format."""

    sample_rate: int


@dataclass(frozen=True)
class AdSplitConfig:
    """Validation split of the training vectors."""

    validation_fraction: float
    validation_mode: str


@dataclass(frozen=True)
class AdNormalizationConfig:
    """Input normalization (applied at load time)."""

    mode: str
    source: str


@dataclass(frozen=True)
class AdConfig:
    """Contents of ``configs/ad.yaml``."""

    dataset: AdDatasetConfig
    audio: AdAudioConfig
    features: LogMelConfig
    split: AdSplitConfig
    normalization: AdNormalizationConfig
    deviations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form (for provenance and the cache key)."""
        return dataclasses.asdict(self)


def ad_config_from_dict(raw: dict[str, Any], where: str = "ad config") -> AdConfig:
    """Build and validate an :class:`AdConfig` from plain data."""
    sections = {"dataset", "audio", "features", "split", "normalization", "deviations"}
    if not isinstance(raw, dict) or set(raw) != sections:
        raise ConfigError(f"{where}: expected exactly the sections {sorted(sections)}")
    audio = _section(raw, "audio", AdAudioConfig, where)
    cfg = AdConfig(
        dataset=_section(raw, "dataset", AdDatasetConfig, where),
        audio=audio,
        features=_section(raw, "features", LogMelConfig, where, sample_rate=audio.sample_rate),
        split=_section(raw, "split", AdSplitConfig, where),
        normalization=_section(raw, "normalization", AdNormalizationConfig, where),
        deviations=tuple(raw["deviations"]),
    )
    ds = cfg.dataset

    def ids_ok(ids: tuple[int, ...]) -> bool:
        return (bool(ids) and all(isinstance(i, int) and 0 <= i <= 99 for i in ids)
                and len(set(ids)) == len(ids))

    checks = [
        (ids_ok(ds.train_ids) and ids_ok(ds.test_ids),
         "dataset.train_ids and test_ids must be non-empty lists of distinct IDs in 0..99"),
        (0 <= cfg.split.validation_fraction < 1, "split.validation_fraction must be in [0, 1)"),
        (cfg.split.validation_mode == "keras_tail",
         "split.validation_mode: only 'keras_tail' is implemented"),
        (cfg.normalization.mode in NORMALIZATION_MODES,
         f"normalization.mode must be one of {list(NORMALIZATION_MODES)}"),
        (cfg.normalization.source == "train",
         "normalization.source: only 'train' is implemented"),
    ]
    for ok, message in checks:
        if not ok:
            raise ConfigError(f"{where}: {message}")
    return cfg


def load_ad_config(path: Path | str = AD_CONFIG_PATH) -> AdConfig:
    """Load and validate ``configs/ad.yaml``."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    return ad_config_from_dict(raw, path.name)


def data_root(cfg: AdConfig) -> Path:
    """The data root from the environment variable named in the config (error if unset)."""
    return _data_root(cfg)  # type: ignore[arg-type]  # only reads cfg.dataset.root_env
