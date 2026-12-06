"""Precomputed KWS features on disk, keyed by a hash of config + file list.

Cache directory: ``$ASCIM_DATA/cache/kws_<key[:16]>/`` with one ``.npz`` per
part (``val``, ``test``, ``train_clean``, ``train_aug1`` … ``train_augK``),
``feature_stats.json`` (normalization statistics from ``train_clean`` only)
and ``meta.json`` (written last; its presence marks a complete cache).

Features are stored un-normalized; :meth:`KwsCache.load` applies the
normalization. Any change of the feature, audio, composition or augmentation
config, or of the file list, changes the key, so stale features are never
reused.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ascim.data.audio import INT16_SCALE, mix_background, read_wav, scale_and_pad, time_shift
from ascim.data.kws_config import KwsConfig, data_root
from ascim.data.kws_splits import (
    Clip,
    KwsFiles,
    class_counts,
    compose,
    excluded_present,
    noise_files,
    scan_files,
)
from ascim.data.mfcc import mfcc
from ascim.utils.provenance import portable

CACHE_FORMAT = 1
CACHE_SUBDIR = "cache"
STATS_FILENAME = "feature_stats.json"
META_FILENAME = "meta.json"
VERIFY_ATOL = 1e-12
_CHUNK = 1024
_READ_THREADS = 8

Log = Callable[[str], None]


@dataclass(frozen=True)
class AugParams:
    """Per-clip augmentation draws of one train copy (index = clip position)."""

    shift: np.ndarray         # samples, positive = later
    noise_file: np.ndarray    # index into the train noise files
    noise_offset: np.ndarray  # first sample of the 1 s noise segment
    volume: np.ndarray        # 0 = no background noise

    def subset(self, indices: list[int]) -> AugParams:
        """Draws of the clips at ``indices``."""
        return AugParams(self.shift[indices], self.noise_file[indices],
                         self.noise_offset[indices], self.volume[indices])


@dataclass(frozen=True)
class KwsPart:
    """One loaded part: features ``[N, frames, n_mfcc]`` float32 and labels ``[N]`` int64."""

    features: torch.Tensor
    labels: torch.Tensor
    clip_ids: tuple[str, ...]


def part_names(cfg: KwsConfig) -> list[str]:
    """All parts of a cache, in build order."""
    return ["val", "test", "train_clean",
            *[f"train_aug{k}" for k in range(1, cfg.augmentation.copies + 1)]]


def part_seed(cfg: KwsConfig, part: str) -> int:
    """Seed of a part: ``data_seed``, or ``data_seed + k`` for augmented copy k."""
    k = int(part.removeprefix("train_aug")) if part.startswith("train_aug") else 0
    return cfg.composition.data_seed + k


def draw_augmentation(cfg: KwsConfig, files: KwsFiles, n: int, seed: int) -> AugParams:
    """Draw time shift and background noise (file, offset, volume) for ``n`` clips."""
    aug = cfg.augmentation
    rng = np.random.default_rng([seed, 0, 2])
    max_shift = cfg.time_shift_samples()
    shift = rng.integers(-max_shift, max_shift + 1, size=n)
    sources = noise_files(cfg, files, "train")
    which = rng.integers(0, len(sources), size=n)
    lengths = np.array([files.noise[name] for name in sources])[which]
    offset = (rng.random(n) * (lengths - cfg.audio.clip_samples)).astype(np.int64)
    use = rng.random(n) < aug.background_frequency
    volume = np.where(use, rng.random(n) * aug.background_volume, 0.0)
    return AugParams(shift, which, offset, volume)


def part_plan(cfg: KwsConfig, files: KwsFiles, part: str) -> tuple[list[Clip], AugParams | None]:
    """Clips and augmentation draws of ``part``."""
    seed = part_seed(cfg, part)
    if part in ("val", "test"):
        return compose(cfg, files, part, seed), None
    clips = compose(cfg, files, "train", seed)
    if part == "train_clean":
        return clips, None
    return clips, draw_augmentation(cfg, files, len(clips), seed)


class _NoiseBank:
    """Noise files loaded once as int16 arrays."""

    def __init__(self, cfg: KwsConfig, files: KwsFiles) -> None:
        self._dir = files.main_dir / cfg.dataset.background_dir
        self._rate = cfg.audio.sample_rate
        self._data: dict[str, np.ndarray] = {}

    def get(self, name: str) -> np.ndarray:
        if name not in self._data:
            self._data[name] = read_wav(self._dir / name, self._rate)
        return self._data[name]


def extract(
    cfg: KwsConfig, files: KwsFiles, clips: list[Clip], aug: AugParams | None = None
) -> np.ndarray:
    """Compute features of ``clips`` (with augmentation draws ``aug``, if given).

    Order of operations per clip: read int16 → scale by the clip maximum and
    zero-pad → time shift → background noise mix and clip to [−1, 1] → MFCC.

    Returns:
        Features ``[N, frames, n_mfcc]`` float32.

    Raises:
        ValueError: naming the clip, if a clip's maximum sample is <= 0.
    """
    n_clip, rate = cfg.audio.clip_samples, cfg.audio.sample_rate
    bank = _NoiseBank(cfg, files)
    sources = noise_files(cfg, files, "train")

    def load(i: int) -> np.ndarray:
        clip = clips[i]
        if clip.start is not None:
            name = clip.rel_path.rsplit("/", 1)[-1]
            raw = bank.get(name)[clip.start: clip.start + n_clip]
        else:
            raw = read_wav(files.path(clip), rate)
        try:
            wave = scale_and_pad(raw, n_clip)
        except ValueError as err:
            raise ValueError(f"clip {clip.clip_id!r}: {err}") from None
        if aug is not None:
            wave = time_shift(wave, int(aug.shift[i]))
            volume = float(aug.volume[i])
            if volume > 0.0:
                start = int(aug.noise_offset[i])
                noise = bank.get(sources[int(aug.noise_file[i])])[start: start + n_clip]
                wave = mix_background(wave, noise.astype(np.float32) / INT16_SCALE, volume)
        return wave

    for name in {c.rel_path.rsplit("/", 1)[-1] for c in clips if c.start is not None}:
        bank.get(name)  # load before threading
    if aug is not None:
        for name in sources:
            bank.get(name)
    out: list[torch.Tensor] = []
    with ThreadPoolExecutor(max_workers=_READ_THREADS) as pool:
        for begin in range(0, len(clips), _CHUNK):
            waves = list(pool.map(load, range(begin, min(begin + _CHUNK, len(clips)))))
            out.append(mfcc(torch.from_numpy(np.stack(waves)), cfg.features))
    n_frames = cfg.features.n_frames(n_clip)
    features = (torch.cat(out).numpy() if out
                else np.zeros((0, n_frames, cfg.features.n_mfcc), dtype=np.float32))
    return features


def cache_key(cfg: KwsConfig, files: KwsFiles) -> str:
    """SHA-256 of the functional config and the file list."""
    config = cfg.to_dict()
    config.pop("deviations")  # documentation only
    payload = {"format": CACHE_FORMAT, "config": config, "file_list": files.file_list_hash()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class KwsCache:
    """A complete feature cache on disk."""

    directory: Path
    key: str
    meta: dict[str, Any]

    @property
    def stats_path(self) -> Path:
        """Path of ``feature_stats.json``."""
        return self.directory / STATS_FILENAME

    def stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-coefficient ``(mean, std)`` from the un-augmented train copy."""
        data = json.loads(self.stats_path.read_text())
        return (torch.tensor(data["mean"], dtype=torch.float32),
                torch.tensor(data["std"], dtype=torch.float32))

    def input_clip(self, percentile: float) -> dict[str, Any]:
        """Percentile of abs(normalized ``train_clean`` features): the fixed input clip.

        Returns ``{"percentile", "global": float, "per_coefficient": [n_mfcc floats]}``.
        Computed once and saved in ``feature_stats.json`` under
        ``abs_percentiles``; later calls read it from there.
        """
        data = json.loads(self.stats_path.read_text())
        saved = data.setdefault("abs_percentiles", {})
        key = f"{percentile:g}"
        if key not in saved:
            x = self.load("train_clean", normalize=True).features.abs()
            flat = x.reshape(-1, x.shape[-1])

            def pct(values: torch.Tensor) -> float:
                k = max(1, int(round(percentile / 100 * values.numel())))
                return float(values.flatten().kthvalue(k).values)

            saved[key] = {"percentile": percentile, "source": "train_clean (normalized)",
                          "global": pct(flat),
                          "per_coefficient": [pct(flat[:, j]) for j in range(flat.shape[1])]}
            self.stats_path.write_text(json.dumps(portable(data), indent=2) + "\n")
        return saved[key]

    def load(self, part: str, normalize: bool = True) -> KwsPart:
        """Load a part; ``normalize`` applies the train-only statistics."""
        if part not in self.meta["parts"]:
            raise KeyError(f"unknown part {part!r}; available: {sorted(self.meta['parts'])}")
        with np.load(self.directory / f"{part}.npz") as data:
            features = torch.from_numpy(data["features"])
            labels = torch.from_numpy(data["labels"].astype(np.int64))
            clip_ids = tuple(data["clip_ids"].tolist())
        if normalize:
            mean, std = self.stats()
            features = (features - mean) / std
        return KwsPart(features, labels, clip_ids)

    def train_part(self, epoch: int) -> str:
        """Part to train on in ``epoch``: augmented copy 1 + (epoch mod K), or the clean copy."""
        copies = self.meta["config"]["augmentation"]["copies"]
        return f"train_aug{1 + epoch % copies}" if copies else "train_clean"


def cache_dir(root: Path, key: str) -> Path:
    """Directory of the cache with this key."""
    return root / CACHE_SUBDIR / f"kws_{key[:16]}"


def open_cache(cfg: KwsConfig, root: Path | None = None,
               files: KwsFiles | None = None) -> KwsCache | None:
    """Return the complete cache for ``cfg`` and the current file list, or ``None``."""
    root = root if root is not None else data_root(cfg)
    files = files if files is not None else scan_files(cfg, root)
    key = cache_key(cfg, files)
    meta_path = cache_dir(root, key) / META_FILENAME
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("key") != key:
        return None
    return KwsCache(meta_path.parent, key, meta)


def build_cache(
    cfg: KwsConfig,
    root: Path | None = None,
    files: KwsFiles | None = None,
    force: bool = False,
    log: Log = lambda message: None,
) -> tuple[KwsCache, bool]:
    """Return the cache for ``cfg``, building it if it does not exist.

    Returns:
        ``(cache, built)`` where ``built`` is ``False`` if a complete cache
        with the same key was reused.
    """
    root = root if root is not None else data_root(cfg)
    files = files if files is not None else scan_files(cfg, root)
    if not force:
        existing = open_cache(cfg, root, files)
        if existing is not None:
            log(f"reusing cache {existing.directory}")
            return existing, False
    key = cache_key(cfg, files)
    directory = cache_dir(root, key)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / META_FILENAME).unlink(missing_ok=True)

    names = cfg.dataset.label_names
    parts: dict[str, Any] = {}
    for part in part_names(cfg):
        started = time.time()
        clips, aug = part_plan(cfg, files, part)
        features = extract(cfg, files, clips, aug)
        np.savez(directory / f"{part}.npz", features=features,
                 labels=np.array([c.label for c in clips], dtype=np.int16),
                 clip_ids=np.array([c.clip_id for c in clips]))
        counts = class_counts(clips, len(names))
        parts[part] = {
            "n": len(clips), "seed": part_seed(cfg, part),
            "class_counts": dict(zip(names, counts, strict=True)),
            "augmented": aug is not None,
        }
        log(f"{part}: {len(clips)} clips in {time.time() - started:.1f} s")
        if part == "train_clean":
            flat = torch.from_numpy(features).to(torch.float64).reshape(-1, features.shape[-1])
            stats = {
                "mode": cfg.normalization.mode, "source": "train_clean", "cache_key": key,
                "n_clips": len(clips), "n_frames": int(flat.shape[0]),
                "mean": flat.mean(dim=0).tolist(), "std": flat.std(dim=0).tolist(),
            }
            (directory / STATS_FILENAME).write_text(json.dumps(portable(stats), indent=2) + "\n")

    meta = {
        "key": key, "format": CACHE_FORMAT, "file_list_hash": files.file_list_hash(),
        "config": cfg.to_dict(), "label_names": list(names), "parts": parts,
        "excluded_clips_present": excluded_present(cfg, files),
        "official_split_sizes": {"train": len(files.train), "val": len(files.val),
                                 "testing_list": len(files.official_test),
                                 "test_archive": len(files.test)},
        "torch": torch.__version__, "numpy": np.__version__,
    }
    (directory / META_FILENAME).write_text(json.dumps(meta, indent=2) + "\n")
    return KwsCache(directory, key, meta), True


def verify_cache(cfg: KwsConfig, cache: KwsCache, files: KwsFiles, n: int = 100,
                 seed: int = 0) -> dict[str, Any]:
    """Re-extract ``n`` random clips (all parts) one by one and compare with the cache.

    A clip matches if every value is within ``VERIFY_ATOL`` (1e-12) of the
    cached one. Bit-identity is not required: values that are essentially zero
    pick up batch-dependent float64 round-off before the cast to float32.

    Returns a dict with ``n``, ``n_match``, ``atol``, ``n_identical``
    (bit-identical clips) and ``max_abs_diff`` over all compared values.
    """
    rng = np.random.default_rng([seed, 99])
    names = part_names(cfg)
    picks: dict[str, list[int]] = {}
    for part in rng.choice(names, size=n).tolist():
        picks.setdefault(part, []).append(-1)
    identical, matching, max_diff, total = 0, 0, 0.0, 0
    for part in names:
        if part not in picks:
            continue
        clips, aug = part_plan(cfg, files, part)
        count = min(len(picks[part]), len(clips))
        indices = sorted(rng.choice(len(clips), size=count, replace=False).tolist())
        cached = cache.load(part, normalize=False)
        for i in indices:
            fresh = extract(cfg, files, [clips[i]], aug.subset([i]) if aug else None)
            stored = cached.features[i].numpy()
            if cached.clip_ids[i] != clips[i].clip_id:
                raise AssertionError(f"{part}[{i}]: clip ID mismatch")
            diff = float(np.max(np.abs(fresh[0] - stored)))
            identical += int(np.array_equal(fresh[0], stored))
            matching += int(diff <= VERIFY_ATOL)
            max_diff = max(max_diff, diff)
            total += 1
    return {"n": total, "n_match": matching, "atol": VERIFY_ATOL,
            "n_identical": identical, "max_abs_diff": max_diff}
