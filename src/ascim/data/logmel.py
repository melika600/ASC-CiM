"""Log-mel front end in plain torch, matching the MLPerf Tiny anomaly-detection reference.

Reference: ``common.py`` (``file_to_vector_array``) in
``mlcommons/tiny/benchmark/training/anomaly_detection``:
``librosa.feature.melspectrogram`` (centred STFT, Hann, power spectrum, Slaney
mel filters) → ``20 / power · log10(mel + eps)`` (decibels) → frames
``[50:250]`` → vectors of 5 consecutive frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

_SLANEY_F_SP = 200.0 / 3.0            # Hz per mel below the break
_SLANEY_BREAK_HZ = 1000.0
_SLANEY_LOGSTEP = math.log(6.4) / 27.0


@dataclass(frozen=True)
class LogMelConfig:
    """Front-end parameters (``features`` section of ``configs/ad.yaml``)."""

    sample_rate: int
    n_fft: int
    hop_length: int
    window: str
    center: bool
    pad_mode: str
    power: float
    n_mels: int
    f_min: float
    f_max: float
    mel_scale: str
    log: str
    log_offset: float
    frame_start: int
    frame_stop: int
    frames: int

    def __post_init__(self) -> None:
        if self.window != "hann_periodic":
            raise ValueError(f"window: only 'hann_periodic' is implemented, got {self.window!r}")
        if self.center is not True or self.pad_mode != "reflect":
            raise ValueError("only center: true with pad_mode: reflect is implemented")
        if self.mel_scale != "slaney":
            raise ValueError(f"mel_scale: only 'slaney' is implemented, got {self.mel_scale!r}")
        if self.log != "db":
            raise ValueError(f"log: only 'db' is implemented, got {self.log!r}")
        if self.power <= 0 or self.log_offset <= 0:
            raise ValueError("power and log_offset must be > 0")
        if not 0 <= self.frame_start < self.frame_stop:
            raise ValueError("need 0 <= frame_start < frame_stop")
        if not 0 < self.frames <= self.n_clip_frames:
            raise ValueError("frames must be in 1..(frame_stop - frame_start)")
        if not 0 <= self.f_min < self.f_max <= self.sample_rate / 2:
            raise ValueError("need 0 <= f_min < f_max <= sample_rate / 2")

    @property
    def n_clip_frames(self) -> int:
        """Frames kept per clip (``frame_stop − frame_start``)."""
        return self.frame_stop - self.frame_start

    @property
    def vectors_per_clip(self) -> int:
        """Feature vectors per clip (sliding window of ``frames`` frames, stride 1)."""
        return self.n_clip_frames - self.frames + 1

    @property
    def n_inputs(self) -> int:
        """Size of one feature vector (``frames × n_mels``)."""
        return self.frames * self.n_mels

    def n_frames(self, n_samples: int) -> int:
        """Number of STFT frames of a clip of ``n_samples`` (centred)."""
        return 1 + n_samples // self.hop_length


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    linear = hz / _SLANEY_F_SP
    log = _SLANEY_BREAK_HZ / _SLANEY_F_SP + np.log(
        np.maximum(hz, _SLANEY_BREAK_HZ) / _SLANEY_BREAK_HZ) / _SLANEY_LOGSTEP
    return np.where(hz >= _SLANEY_BREAK_HZ, log, linear)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    break_mel = _SLANEY_BREAK_HZ / _SLANEY_F_SP
    log = _SLANEY_BREAK_HZ * np.exp(_SLANEY_LOGSTEP * (np.maximum(mel, break_mel) - break_mel))
    return np.where(mel >= break_mel, log, _SLANEY_F_SP * mel)


def slaney_mel_filters(n_mels: int, n_fft: int, sample_rate: int, f_min: float,
                       f_max: float) -> np.ndarray:
    """``librosa.filters.mel`` (``htk=False``, Slaney norm) as ``[n_bins, n_mels]`` float64.

    Triangles are linear in Hz between band edges that are equally spaced on
    the Slaney mel scale; each triangle is scaled by 2 / (its width in Hz).
    """
    bins_hz = np.linspace(0.0, sample_rate / 2.0, 1 + n_fft // 2)
    edges = _mel_to_hz(np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2))
    widths = np.diff(edges)
    ramps = edges[:, None] - bins_hz[None, :]
    lower = -ramps[:-2] / widths[:-1, None]
    upper = ramps[2:] / widths[1:, None]
    weights = np.maximum(0.0, np.minimum(lower, upper))
    weights *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    return weights.T


def log_mel(wave: torch.Tensor, cfg: LogMelConfig) -> torch.Tensor:
    """Log-mel frames ``frame_start..frame_stop`` of ``wave`` (``[N, n_samples]``).

    Returns ``[N, frame_stop − frame_start, n_mels]`` float32, in dB. The
    computation runs in float64 on the CPU so the result does not depend on
    batch size or device.

    Raises:
        ValueError: if the clips have fewer than ``frame_stop`` frames.
    """
    if wave.dim() != 2:
        raise ValueError(f"wave must be [N, n_samples], got shape {tuple(wave.shape)}")
    if cfg.n_frames(wave.shape[1]) < cfg.frame_stop:
        raise ValueError(f"clip of {wave.shape[1]} samples has {cfg.n_frames(wave.shape[1])} "
                         f"frames, fewer than frame_stop = {cfg.frame_stop}")
    x = wave.to(device="cpu", dtype=torch.float64)
    half = cfg.n_fft // 2
    padded = torch.nn.functional.pad(x[:, None, :], (half, half), mode="reflect")[:, 0, :]
    frames = padded.unfold(-1, cfg.n_fft, cfg.hop_length)[:, cfg.frame_start: cfg.frame_stop]
    n = torch.arange(cfg.n_fft, dtype=torch.float64)
    window = 0.5 - 0.5 * torch.cos(2.0 * math.pi * n / cfg.n_fft)  # periodic Hann
    spectrum = torch.fft.rfft(frames * window).abs() ** cfg.power
    mel = torch.from_numpy(
        slaney_mel_filters(cfg.n_mels, cfg.n_fft, cfg.sample_rate, cfg.f_min, cfg.f_max))
    return (20.0 / cfg.power * torch.log10(spectrum @ mel + cfg.log_offset)).to(torch.float32)


def to_vectors(frames: torch.Tensor, n_frames: int) -> torch.Tensor:
    """All feature vectors of clips ``[N, T, n_mels]`` as ``[N · (T − n_frames + 1), n_frames · n_mels]``.

    Vector ``t`` of a clip is frames ``t .. t + n_frames − 1`` concatenated,
    index = frame · n_mels + mel (``common.py`` step 06). Order: clip, then t.
    """
    windows = frames.unfold(1, n_frames, 1)          # [N, V, n_mels, n_frames]
    return windows.permute(0, 1, 3, 2).reshape(-1, n_frames * frames.shape[2])
