"""Typed loader for ``configs/kws.yaml`` and the ``$ASCIM_DATA`` data root."""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ascim.data.mfcc import MfccConfig
from ascim.utils.config import CONFIG_DIR, ConfigError

KWS_CONFIG_PATH = CONFIG_DIR / "kws.yaml"
MODES = ("balanced", "mlperf_tfds")


@dataclass(frozen=True)
class DatasetConfig:
    """Where the data is and how labels are named."""

    root_env: str
    train_dir: str
    test_dir: str
    train_url: str
    test_url: str
    words: tuple[str, ...]
    background_dir: str
    validation_noise_file: str

    @property
    def silence_label(self) -> int:
        """Label index of silence (after the words)."""
        return len(self.words)

    @property
    def unknown_label(self) -> int:
        """Label index of unknown (last)."""
        return len(self.words) + 1

    @property
    def label_names(self) -> tuple[str, ...]:
        """Class names in label order."""
        return (*self.words, "silence", "unknown")


@dataclass(frozen=True)
class CompositionConfig:
    """Which clips make up train and validation."""

    mode: str
    silence_percentage: float
    unknown_percentage: float
    data_seed: int
    tfds_silence_hop_samples: int
    excluded_clips: tuple[str, ...]


@dataclass(frozen=True)
class AudioConfig:
    """Clip format and amplitude scaling."""

    sample_rate: int
    clip_samples: int
    scaling: str


@dataclass(frozen=True)
class AugmentationConfig:
    """Train-only waveform augmentation."""

    copies: int
    background_frequency: float
    background_volume: float
    time_shift_ms: float


@dataclass(frozen=True)
class NormalizationConfig:
    """Feature normalization."""

    mode: str
    source: str


@dataclass(frozen=True)
class KwsConfig:
    """Contents of ``configs/kws.yaml``."""

    dataset: DatasetConfig
    composition: CompositionConfig
    audio: AudioConfig
    features: MfccConfig
    augmentation: AugmentationConfig
    normalization: NormalizationConfig
    deviations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form (for provenance and the cache key)."""
        return dataclasses.asdict(self)

    def time_shift_samples(self) -> int:
        """Maximum time shift in samples."""
        return int(self.audio.sample_rate * self.augmentation.time_shift_ms / 1000)


def _section(raw: dict[str, Any], name: str, cls: type, where: str, **extra: Any) -> Any:
    fields = {f.name for f in dataclasses.fields(cls)} - set(extra)
    data = raw.get(name)
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: {name}: expected a mapping")
    missing, unknown = fields - set(data), set(data) - fields
    if missing:
        raise ConfigError(f"{where}: {name}: missing key(s) {sorted(missing)}")
    if unknown:
        raise ConfigError(f"{where}: {name}: unknown key(s) {sorted(unknown)}")
    values = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    try:
        return cls(**values, **extra)
    except (TypeError, ValueError) as err:
        raise ConfigError(f"{where}: {name}: {err}") from None


def kws_config_from_dict(raw: dict[str, Any], where: str = "kws config") -> KwsConfig:
    """Build and validate a :class:`KwsConfig` from plain data."""
    sections = {"dataset", "composition", "audio", "features", "augmentation",
                "normalization", "deviations"}
    if not isinstance(raw, dict) or set(raw) != sections:
        raise ConfigError(f"{where}: expected exactly the sections {sorted(sections)}")
    audio = _section(raw, "audio", AudioConfig, where)
    cfg = KwsConfig(
        dataset=_section(raw, "dataset", DatasetConfig, where),
        composition=_section(raw, "composition", CompositionConfig, where),
        audio=audio,
        features=_section(raw, "features", MfccConfig, where, sample_rate=audio.sample_rate),
        augmentation=_section(raw, "augmentation", AugmentationConfig, where),
        normalization=_section(raw, "normalization", NormalizationConfig, where),
        deviations=tuple(raw["deviations"]),
    )
    comp, aug = cfg.composition, cfg.augmentation
    checks = [
        (comp.mode in MODES, f"composition.mode must be one of {list(MODES)}"),
        (0 <= comp.silence_percentage <= 100 and 0 <= comp.unknown_percentage <= 100,
         "composition percentages must be in [0, 100]"),
        (isinstance(comp.data_seed, int) and comp.data_seed >= 0,
         "composition.data_seed must be an integer >= 0"),
        (comp.tfds_silence_hop_samples > 0, "composition.tfds_silence_hop_samples must be > 0"),
        (isinstance(comp.excluded_clips, tuple)
         and all(isinstance(c, str) and c.count("/") == 1 for c in comp.excluded_clips)
         and len(set(comp.excluded_clips)) == len(comp.excluded_clips),
         "composition.excluded_clips must be a list of distinct 'word/file.wav' paths"),
        (audio.scaling == "clip_max", "audio.scaling: only 'clip_max' is implemented"),
        (audio.clip_samples >= cfg.features.window_samples,
         "audio.clip_samples must be >= features.window_samples"),
        (isinstance(aug.copies, int) and aug.copies >= 0, "augmentation.copies must be >= 0"),
        (0 <= aug.background_frequency <= 1, "augmentation.background_frequency must be in [0, 1]"),
        (0 <= aug.background_volume <= 1, "augmentation.background_volume must be in [0, 1]"),
        (aug.time_shift_ms >= 0, "augmentation.time_shift_ms must be >= 0"),
        (cfg.normalization.mode == "per_coefficient",
         "normalization.mode: only 'per_coefficient' is implemented"),
        (cfg.normalization.source == "train_clean",
         "normalization.source: only 'train_clean' is implemented"),
        (len(set(cfg.dataset.words)) == len(cfg.dataset.words) and cfg.dataset.words
         and all(isinstance(w, str) for w in cfg.dataset.words),
         "dataset.words must be a non-empty list of distinct strings"),
    ]
    for ok, message in checks:
        if not ok:
            raise ConfigError(f"{where}: {message}")
    return cfg


def load_kws_config(path: Path | str = KWS_CONFIG_PATH) -> KwsConfig:
    """Load and validate ``configs/kws.yaml``."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    return kws_config_from_dict(raw, path.name)


def data_root(cfg: KwsConfig) -> Path:
    """Return the data root from the environment variable named in the config.

    Raises:
        ConfigError: if the variable is not set.
    """
    value = os.environ.get(cfg.dataset.root_env)
    if not value:
        raise ConfigError(
            f"environment variable {cfg.dataset.root_env} is not set; point it at the "
            "data directory outside the repository, e.g. "
            f"`conda env config vars set {cfg.dataset.root_env}=$HOME/datasets/ascim -n ascim`"
        )
    return Path(value).expanduser()
