"""WAV reading, amplitude scaling and waveform augmentation for KWS.

Order of operations, as in the MLPerf Tiny reference (``get_dataset.py``):
int16 samples → float → divide by the clip's maximum sample (an error if
it is <= 0) → zero-pad to the
clip length → (train only) time shift, add background noise × volume, clip to
[−1, 1] → features. The scaling comes BEFORE the noise mixing, and the
background noise itself is not rescaled (it is int16 / 32768, as
``tf.audio.decode_wav`` returns it).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile

INT16_SCALE = 32768.0


def read_wav(path: Path | str, sample_rate: int, start: int = 0,
             frames: int = -1) -> np.ndarray:
    """Read a mono 16-bit WAV (or ``frames`` samples from ``start``) as int16.

    Uses ``soundfile``; torchaudio/TorchCodec are not involved.
    """
    data, rate = soundfile.read(str(path), start=start, frames=frames, dtype="int16",
                                always_2d=False)
    if rate != sample_rate:
        raise ValueError(f"{path}: sample rate {rate}, expected {sample_rate}")
    if data.ndim != 1:
        raise ValueError(f"{path}: expected mono audio, got shape {data.shape}")
    return data


def wav_frames(path: Path | str) -> int:
    """Number of samples in a WAV file."""
    return int(soundfile.info(str(path)).frames)


def scale_and_pad(samples: np.ndarray, clip_samples: int) -> np.ndarray:
    """Scale an int16 clip by its maximum sample and zero-pad it at the end.

    Matches ``wav / tf.reduce_max(wav)`` followed by ``tf.pad`` in the
    reference: the divisor is the signed maximum, not the absolute maximum.

    Returns:
        The clip as float32 of length ``clip_samples``.

    Raises:
        ValueError: if the maximum sample is <= 0 (all-zero, all-negative or
            empty clip). Such a clip cannot be scaled this way and must be
            listed in ``composition.excluded_clips``.
    """
    x = samples[:clip_samples].astype(np.float32)
    peak = float(x.max()) if x.size else 0.0
    if peak <= 0.0:
        raise ValueError(f"maximum sample is {peak:g} (<= 0): the clip cannot be scaled by its "
                         "maximum; add it to composition.excluded_clips")
    out = np.zeros(clip_samples, dtype=np.float32)
    out[: x.size] = x / peak
    return out


def time_shift(clip: np.ndarray, shift: int) -> np.ndarray:
    """Shift a clip by ``shift`` samples (positive = later), filling with zeros."""
    if shift == 0:
        return clip
    out = np.zeros_like(clip)
    if shift > 0:
        out[shift:] = clip[:-shift]
    else:
        out[:shift] = clip[-shift:]
    return out


def mix_background(clip: np.ndarray, background: np.ndarray, volume: float) -> np.ndarray:
    """Add ``background`` (float, [−1, 1]) times ``volume`` and clip to [−1, 1].

    ``volume == 0`` returns the clip unchanged, as the reference only clips
    inside the noise branch.
    """
    if volume == 0.0:
        return clip
    return np.clip(clip + volume * background, -1.0, 1.0).astype(np.float32)
