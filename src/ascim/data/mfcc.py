"""MFCC front end in plain torch, matching the MLPerf Tiny KWS reference.

Reference: ``get_dataset.py`` (feature_type "mfcc") in
``mlcommons/tiny/benchmark/training/keyword_spotting``:
``tf.signal.stft`` (Hann, no centering) → magnitude →
``tf.signal.linear_to_mel_weight_matrix`` → ``log(mel + 1e-6)`` →
``tf.signal.mfccs_from_log_mel_spectrograms[..., :n_mfcc]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

_MEL_BREAK_HZ = 700.0
_MEL_HIGH_Q = 1127.0


@dataclass(frozen=True)
class MfccConfig:
    """Front-end parameters (``features`` section of ``configs/kws.yaml``)."""

    sample_rate: int
    window_samples: int
    hop_samples: int
    fft_length: int
    window: str
    spectrum: str
    n_mels: int
    f_min: float
    f_max: float
    mel_scale: str
    log_offset: float
    dct: str
    n_mfcc: int

    def __post_init__(self) -> None:
        if self.window != "hann_periodic":
            raise ValueError(f"window: only 'hann_periodic' is implemented, got {self.window!r}")
        if self.spectrum != "magnitude":
            raise ValueError(f"spectrum: only 'magnitude' is implemented, got {self.spectrum!r}")
        if self.mel_scale != "tf_htk":
            raise ValueError(f"mel_scale: only 'tf_htk' is implemented, got {self.mel_scale!r}")
        if self.dct != "tf_type2":
            raise ValueError(f"dct: only 'tf_type2' is implemented, got {self.dct!r}")
        if self.fft_length < self.window_samples:
            raise ValueError("fft_length must be >= window_samples")
        if not 0 < self.n_mfcc <= self.n_mels:
            raise ValueError("n_mfcc must be in 1..n_mels")

    def n_frames(self, n_samples: int) -> int:
        """Number of frames for a clip of ``n_samples`` (no centering, no end padding)."""
        if n_samples < self.window_samples:
            return 0
        return 1 + (n_samples - self.window_samples) // self.hop_samples


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return _MEL_HIGH_Q * np.log1p(np.asarray(hz, dtype=np.float64) / _MEL_BREAK_HZ)


def mel_weight_matrix(
    n_mels: int, n_bins: int, sample_rate: int, f_min: float, f_max: float
) -> np.ndarray:
    """``tf.signal.linear_to_mel_weight_matrix`` as a ``[n_bins, n_mels]`` float64 array.

    HTK mel scale; triangles are linear in mel; the DC bin gets zero weight.
    """
    bins_hz = np.linspace(0.0, sample_rate / 2.0, n_bins)[1:]  # DC bin excluded
    bins_mel = _hz_to_mel(bins_hz)[:, None]
    edges = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    lower, center, upper = edges[None, :-2], edges[None, 1:-1], edges[None, 2:]
    lower_slopes = (bins_mel - lower) / (center - lower)
    upper_slopes = (upper - bins_mel) / (upper - center)
    weights = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
    return np.pad(weights, [[1, 0], [0, 0]])


def dct_matrix(n_mels: int, n_mfcc: int) -> np.ndarray:
    """DCT of ``tf.signal.mfccs_from_log_mel_spectrograms`` as ``[n_mels, n_mfcc]``.

    Unnormalized DCT-II (2·Σ x_n cos(πk(2n+1)/(2N))) times 1/sqrt(2N).
    """
    n = np.arange(n_mels, dtype=np.float64)[:, None]
    k = np.arange(n_mfcc, dtype=np.float64)[None, :]
    return 2.0 * np.cos(math.pi * k * (2.0 * n + 1.0) / (2.0 * n_mels)) / math.sqrt(2.0 * n_mels)


def mfcc(wave: torch.Tensor, cfg: MfccConfig) -> torch.Tensor:
    """Compute MFCCs of ``wave`` (``[N, n_samples]``) as ``[N, n_frames, n_mfcc]`` float32.

    The computation runs in float64 on the CPU so the result does not depend
    on batch size or device; it is cast to float32 at the end.
    """
    if wave.dim() != 2:
        raise ValueError(f"wave must be [N, n_samples], got shape {tuple(wave.shape)}")
    x = wave.to(device="cpu", dtype=torch.float64)
    frames = x.unfold(-1, cfg.window_samples, cfg.hop_samples)
    n = torch.arange(cfg.window_samples, dtype=torch.float64)
    window = 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / cfg.window_samples)  # periodic Hann
    spectrum = torch.fft.rfft(frames * window, n=cfg.fft_length).abs()
    mel = torch.from_numpy(
        mel_weight_matrix(cfg.n_mels, spectrum.shape[-1], cfg.sample_rate, cfg.f_min, cfg.f_max)
    )
    log_mel = torch.log(spectrum @ mel + cfg.log_offset)
    return (log_mel @ torch.from_numpy(dct_matrix(cfg.n_mels, cfg.n_mfcc))).to(torch.float32)
