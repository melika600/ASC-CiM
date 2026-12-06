"""Precomputed anomaly-detection features on disk, keyed by a hash of config + file list.

Cache directory: ``$ASCIM_DATA/cache/ad_<key[:16]>/`` with ``train.npz`` (all
training clips in file order; the validation clips are its tail), ``test.npz``,
``feature_stats.json`` (per-mel-bin statistics of the training vectors) and
``meta.json`` (written last; its presence marks a complete cache).

Stored per clip: the log-mel frames ``frame_start..frame_stop`` in dB,
un-normalized, ``[clips, 200, 128]`` float32. The 640-value vectors are views
of them (:func:`ascim.data.logmel.to_vectors`). The normalization is applied
when a part is loaded and is not part of the key.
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

from ascim.data.ad_config import NORMALIZATION_MODES, AdConfig, data_root
from ascim.data.ad_splits import AdClip, AdFiles, clip_counts, scan_files, train_split
from ascim.data.audio import INT16_SCALE, read_wav
from ascim.data.logmel import log_mel
from ascim.utils.provenance import portable

CACHE_FORMAT = 1
CACHE_SUBDIR = "cache"
STATS_FILENAME = "feature_stats.json"
META_FILENAME = "meta.json"
VERIFY_ATOL = 1e-12
_READ_THREADS = 8

Log = Callable[[str], None]


@dataclass(frozen=True)
class AdPart:
    """One loaded part: log-mel frames ``[N, T, n_mels]`` float32 and per-clip labels."""

    frames: torch.Tensor
    machine_ids: torch.Tensor   # [N] int64
    labels: torch.Tensor        # [N] int64, 0 = normal, 1 = anomaly
    clip_names: tuple[str, ...]


def extract(cfg: AdConfig, files: AdFiles, split: str, clips: list[AdClip]) -> np.ndarray:
    """Log-mel frames of ``clips`` as ``[N, frame_stop − frame_start, n_mels]`` float32.

    Per clip: read int16 → divide by 32768 (as ``librosa.load``) → log-mel.

    Raises:
        ValueError: naming the clip, if it is too short for ``frame_stop`` frames.
    """
    def one(clip: AdClip) -> np.ndarray:
        raw = read_wav(files.path(split, clip), cfg.audio.sample_rate)
        wave = torch.from_numpy(raw.astype(np.float64) / INT16_SCALE)[None, :]
        try:
            return log_mel(wave, cfg.features)[0].numpy()
        except ValueError as err:
            raise ValueError(f"clip {split}/{clip.name}: {err}") from None

    with ThreadPoolExecutor(max_workers=_READ_THREADS) as pool:
        out = list(pool.map(one, clips))
    shape = (0, cfg.features.n_clip_frames, cfg.features.n_mels)
    return np.stack(out) if out else np.zeros(shape, dtype=np.float32)


def frame_weights(n_clip_frames: int, frames: int) -> np.ndarray:
    """Number of feature vectors of a clip that contain each frame (``[n_clip_frames]``)."""
    j = np.arange(n_clip_frames)
    return np.minimum(np.minimum(j, n_clip_frames - 1 - j),
                      min(frames - 1, n_clip_frames - frames)) + 1


def vector_statistics(features: np.ndarray, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-mel-bin mean and std (unbiased) over all vectors of ``features`` ``[N, T, n_mels]``.

    Equal to the statistics of the expanded vector array, computed from the
    frames with each frame weighted by the number of vectors that contain it.
    """
    w = frame_weights(features.shape[1], frames).astype(np.float64)
    n = features.shape[0] * w.sum()
    x = features.astype(np.float64)
    mean = np.einsum("ntm,t->m", x, w) / n
    var = np.einsum("ntm,t->m", (x - mean) ** 2, w) / (n - 1)
    return mean, np.sqrt(var)


def weighted_kth(values: np.ndarray, weights: np.ndarray, percentile: float) -> float:
    """The ``round(percentile/100 · W)``-th smallest value of ``values`` repeated ``weights`` times."""
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    k = max(1, int(round(percentile / 100 * int(cumulative[-1]))))
    return float(values[order[np.searchsorted(cumulative, k)]])


def cache_key(cfg: AdConfig, files: AdFiles) -> str:
    """SHA-256 of the functional config and the file list."""
    config = cfg.to_dict()
    config.pop("deviations")      # documentation only
    config.pop("normalization")   # applied at load time
    payload = {"format": CACHE_FORMAT, "config": config, "file_list": files.file_list_hash()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class AdCache:
    """A complete feature cache on disk."""

    directory: Path
    key: str
    meta: dict[str, Any]

    @property
    def stats_path(self) -> Path:
        """Path of ``feature_stats.json``."""
        return self.directory / STATS_FILENAME

    @property
    def n_train_clips(self) -> int:
        """Training clips (the first clips of ``train.npz``; the rest validate)."""
        return int(self.meta["split"]["train_clips"])

    @property
    def frames_per_vector(self) -> int:
        """Frames per feature vector."""
        return int(self.meta["config"]["features"]["frames"])

    def _variant(self, normalization: str, frames: int | None) -> tuple[dict[str, Any], dict, bool]:
        """Statistics entry of ``(normalization, frames per vector)`` in ``feature_stats.json``.

        Returns ``(entry, whole file, changed)``. The entry of ``per_mel_bin``
        with the cache's own frame count is the top level of the file (written
        when the cache is built); any other one is computed on first use and
        kept under ``variants``. The frame count matters because a frame is
        weighted by the number of vectors that contain it.
        """
        frames = self.frames_per_vector if frames is None else frames
        data = json.loads(self.stats_path.read_text())
        if normalization == "per_mel_bin" and frames == self.frames_per_vector:
            return data, data, False
        key = f"{normalization}_frames{frames}"
        variants = data.setdefault("variants", {})
        if key in variants:
            return variants[key], data, False
        with np.load(self.directory / "train.npz") as stored:
            x = stored["frames"][: self.n_train_clips]
        mean, std = vector_statistics(x, frames)
        if normalization == "global":
            w = frame_weights(x.shape[1], frames).astype(np.float64)
            n = x.shape[0] * w.sum() * x.shape[2]
            total = float(np.einsum("ntm,t->", x.astype(np.float64), w) / n)
            var = float(np.einsum("ntm,t->", (x.astype(np.float64) - total) ** 2, w) / (n - 1))
            mean, std = np.array(total), np.array(np.sqrt(var))
        variants[key] = {"mode": normalization, "frames_per_vector": frames,
                         "source": "training vectors (validation tail excluded)",
                         "mean": mean.tolist(), "std": std.tolist()}
        return variants[key], data, True

    def stats(self, normalization: str = "per_mel_bin",
              frames: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``(mean, std)`` of the training vectors: per mel bin (``[n_mels]``) or global (scalars).

        ``frames``: frames per vector (default: the cache's own).
        """
        if normalization not in ("per_mel_bin", "global"):
            raise ValueError(f"no statistics for normalization {normalization!r}")
        entry, data, changed = self._variant(normalization, frames)
        if changed:
            self.stats_path.write_text(json.dumps(portable(data), indent=2) + "\n")
        return (torch.tensor(entry["mean"], dtype=torch.float32),
                torch.tensor(entry["std"], dtype=torch.float32))

    def load(self, part: str, normalization: str = "per_mel_bin",
             frames: int | None = None) -> AdPart:
        """Load ``train``, ``val`` or ``test``.

        ``normalization``: ``per_mel_bin``, ``global`` or ``none``. ``frames``:
        frames per vector of the model that will use the part (default: the
        cache's own); it only selects the normalization statistics.
        """
        if part not in ("train", "val", "test"):
            raise KeyError(f"unknown part {part!r}; available: train, val, test")
        if normalization not in NORMALIZATION_MODES:
            raise ValueError(f"normalization must be one of {list(NORMALIZATION_MODES)}")
        with np.load(self.directory / ("test.npz" if part == "test" else "train.npz")) as data:
            pick = {"train": slice(None, self.n_train_clips),
                    "val": slice(self.n_train_clips, None), "test": slice(None)}[part]
            frames_ = torch.from_numpy(data["frames"][pick])
            machine_ids = torch.from_numpy(data["machine_ids"][pick].astype(np.int64))
            labels = torch.from_numpy(data["labels"][pick].astype(np.int64))
            names = tuple(data["clip_names"][pick].tolist())
        if normalization != "none":
            mean, std = self.stats(normalization, frames)
            frames_ = (frames_ - mean) / std
        return AdPart(frames_, machine_ids, labels, names)

    def input_clip(self, percentile: float, normalization: str = "per_mel_bin",
                   frames: int | None = None) -> dict[str, Any]:
        """Percentile of abs(normalized training vectors): the fixed input clip.

        Returns ``{"percentile", "global": float, "per_mel_bin": [n_mels floats]}``
        (``global`` here means one clip for all inputs). Computed once per
        ``(normalization, frames)`` and saved in ``feature_stats.json`` under
        ``abs_percentiles``; later calls read it from there.
        """
        self.stats(normalization, frames)                      # make sure the entry exists
        entry, data, _ = self._variant(normalization, frames)
        saved = entry.setdefault("abs_percentiles", {})
        key = f"{percentile:g}"
        if key not in saved:
            n = self.frames_per_vector if frames is None else frames
            x = self.load("train", normalization, frames).frames.abs().numpy()
            w = frame_weights(x.shape[1], n)
            full = np.broadcast_to(w[None, :, None], x.shape)
            saved[key] = {
                "percentile": percentile, "source": "training vectors (normalized)",
                "global": weighted_kth(x.reshape(-1), full.reshape(-1), percentile),
                "per_mel_bin": [weighted_kth(x[:, :, m].reshape(-1), full[:, :, m].reshape(-1),
                                             percentile) for m in range(x.shape[2])],
            }
            self.stats_path.write_text(json.dumps(portable(data), indent=2) + "\n")
        return saved[key]


def cache_dir(root: Path, key: str) -> Path:
    """Directory of the cache with this key."""
    return root / CACHE_SUBDIR / f"ad_{key[:16]}"


def open_cache(cfg: AdConfig, root: Path | None = None,
               files: AdFiles | None = None) -> AdCache | None:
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
    return AdCache(meta_path.parent, key, meta)


def build_cache(
    cfg: AdConfig,
    root: Path | None = None,
    files: AdFiles | None = None,
    force: bool = False,
    log: Log = lambda message: None,
) -> tuple[AdCache, bool]:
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

    feat = cfg.features
    n_train, n_val = train_split(len(files.train), feat.vectors_per_clip,
                                 cfg.split.validation_fraction)
    for split, clips in (("train", list(files.train)), ("test", list(files.test))):
        started = time.time()
        frames = extract(cfg, files, split, clips)
        np.savez(directory / f"{split}.npz", frames=frames,
                 machine_ids=np.array([c.machine_id for c in clips], dtype=np.int16),
                 labels=np.array([c.label for c in clips], dtype=np.int8),
                 clip_names=np.array([c.name for c in clips]))
        log(f"{split}: {len(clips)} clips in {time.time() - started:.1f} s")
        if split == "train":
            mean, std = vector_statistics(frames[:n_train], feat.frames)
            stats = {
                "mode": "per_mel_bin", "source": "training vectors (validation tail excluded)",
                "cache_key": key, "n_clips": n_train,
                "n_vectors": n_train * feat.vectors_per_clip,
                "mean": mean.tolist(), "std": std.tolist(),
            }
            (directory / STATS_FILENAME).write_text(json.dumps(portable(stats), indent=2) + "\n")

    meta = {
        "key": key, "format": CACHE_FORMAT, "file_list_hash": files.file_list_hash(),
        "config": cfg.to_dict(), "clip_counts": clip_counts(files),
        "split": {"train_clips": n_train, "val_clips": n_val,
                  "train_vectors": n_train * feat.vectors_per_clip,
                  "val_vectors": n_val * feat.vectors_per_clip,
                  "val_first_clip": files.train[n_train].name if n_val else None,
                  "test_clips": len(files.test),
                  "test_vectors": len(files.test) * feat.vectors_per_clip},
        "ignored_files": len(files.ignored),
        "torch": torch.__version__, "numpy": np.__version__,
    }
    (directory / META_FILENAME).write_text(json.dumps(meta, indent=2) + "\n")
    return AdCache(directory, key, meta), True


def verify_cache(cfg: AdConfig, cache: AdCache, files: AdFiles, n: int = 100,
                 seed: int = 0) -> dict[str, Any]:
    """Re-extract ``n`` random clips (train and test) and compare with the cache.

    Returns a dict with ``n``, ``n_match`` (within ``VERIFY_ATOL``), ``atol``,
    ``n_identical`` (bit-identical clips) and ``max_abs_diff``.
    """
    rng = np.random.default_rng([seed, 99])
    identical, matching, max_diff, total = 0, 0, 0.0, 0
    for split, clips in (("train", files.train), ("test", files.test)):
        count = min(n // 2, len(clips))
        indices = sorted(rng.choice(len(clips), size=count, replace=False).tolist())
        with np.load(cache.directory / f"{split}.npz") as data:
            stored, names = data["frames"], data["clip_names"].tolist()
        for i in indices:
            if names[i] != clips[i].name:
                raise AssertionError(f"{split}[{i}]: clip name mismatch")
            fresh = extract(cfg, files, split, [clips[i]])[0]
            diff = float(np.max(np.abs(fresh - stored[i])))
            identical += int(np.array_equal(fresh, stored[i]))
            matching += int(diff <= VERIFY_ATOL)
            max_diff = max(max_diff, diff)
            total += 1
    return {"n": total, "n_match": matching, "atol": VERIFY_ATOL,
            "n_identical": identical, "max_abs_diff": max_diff}
