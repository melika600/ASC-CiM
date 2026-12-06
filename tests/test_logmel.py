"""Tests for the log-mel front end."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ascim.data.ad_config import load_ad_config
from ascim.data.logmel import LogMelConfig, log_mel, slaney_mel_filters, to_vectors

CFG: LogMelConfig = load_ad_config().features
FIXTURE = Path(__file__).parent / "fixtures" / "ad_librosa_logmel.npz"

# One absolute bound in dB against the librosa fixture (librosa computes in float32).
LIBROSA_ATOL_DB = 1e-4


def _waves(n: int = 2, samples: int = 136000, seed: int = 0) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(seed).uniform(-1, 1, (n, samples)))


def test_config_is_the_reference_front_end() -> None:
    assert (CFG.n_fft, CFG.hop_length, CFG.n_mels, CFG.power, CFG.frames) == (1024, 512, 128, 2.0, 5)
    assert (CFG.frame_start, CFG.frame_stop) == (50, 250)
    assert CFG.log == "db" and CFG.log_offset == sys.float_info.epsilon
    assert CFG.n_clip_frames == 200 and CFG.vectors_per_clip == 196 and CFG.n_inputs == 640
    assert CFG.n_clip_frames * CFG.hop_length / CFG.sample_rate == 6.4   # the central 6.4 s
    assert CFG.n_frames(176000) == 344                                    # an 11 s clip


def test_shape_and_too_short_clip() -> None:
    out = log_mel(_waves(), CFG)
    assert out.shape == (2, 200, 128) and out.dtype == torch.float32
    with pytest.raises(ValueError, match="fewer than frame_stop"):
        log_mel(_waves(1, 249 * 512 - 1), CFG)
    assert log_mel(_waves(1, 249 * 512), CFG).shape == (1, 200, 128)


def test_result_does_not_depend_on_the_batch_or_on_audio_outside_the_window() -> None:
    waves = _waves(3)
    together = log_mel(waves, CFG)
    assert torch.equal(together[1], log_mel(waves[1:2], CFG)[0])
    changed = waves.clone()
    changed[:, : 50 * 512 - 512] = 0.0            # before the first frame's window
    changed[:, 249 * 512 + 512:] = 0.0            # after the last frame's window
    assert torch.equal(log_mel(changed, CFG), together)


def test_log_is_decibel_of_the_power_spectrum() -> None:
    waves = _waves(1)
    base = log_mel(waves, CFG)
    assert torch.allclose(log_mel(10.0 * waves, CFG), base + 20.0, atol=1e-4)   # ×10 = +20 dB
    magnitude = dataclasses.replace(CFG, power=1.0)
    assert torch.allclose(log_mel(10.0 * waves, magnitude), log_mel(waves, magnitude) + 20.0,
                          atol=1e-4)
    silent = log_mel(torch.zeros(1, 136000, dtype=torch.float64), CFG)
    assert torch.allclose(silent, torch.full_like(silent, 10 * np.log10(sys.float_info.epsilon)))


def test_mel_filters() -> None:
    w = slaney_mel_filters(CFG.n_mels, CFG.n_fft, CFG.sample_rate, CFG.f_min, CFG.f_max)
    assert w.shape == (513, 128) and (w >= 0).all()
    assert (w.sum(axis=0) > 0).all()                       # no empty filter
    peaks = w.argmax(axis=0)
    assert (np.diff(peaks) > 0).all()                      # centres increase with the band
    area = w.sum(axis=0) * (CFG.sample_rate / CFG.n_fft)   # Slaney norm: unit area in Hz
    assert np.allclose(area, 1.0, atol=0.2)


def test_invalid_configs() -> None:
    for change in ({"window": "hamming"}, {"center": False}, {"pad_mode": "constant"},
                   {"mel_scale": "htk"}, {"log": "natural"}, {"frame_start": 250},
                   {"frames": 201}, {"f_max": 9000.0}, {"log_offset": 0.0}):
        with pytest.raises(ValueError):
            dataclasses.replace(CFG, **change)


def test_to_vectors_matches_the_reference_layout() -> None:
    frames = torch.arange(2 * 7 * 3, dtype=torch.float32).reshape(2, 7, 3)   # [clips, T, mels]
    vectors = to_vectors(frames, 5)
    assert vectors.shape == (2 * 3, 15)
    # common.py step 06: vector_array[:, n_mels*t : n_mels*(t+1)] = log_mel[:, t : t+size].T
    for clip in range(2):
        log_mel_spectrogram = frames[clip].numpy().T                          # [mels, T]
        size = 7 - 5 + 1
        expected = np.zeros((size, 15))
        for t in range(5):
            expected[:, 3 * t: 3 * (t + 1)] = log_mel_spectrogram[:, t: t + size].T
        assert np.array_equal(vectors[clip * size: (clip + 1) * size].numpy(), expected)


def test_matches_librosa_fixture() -> None:
    """Against ``librosa.feature.melspectrogram`` as called by the reference ``common.py``.

    The fixture is made once by ``scripts/make_ad_librosa_fixture.py`` in a
    throwaway environment; librosa is not imported here.
    """
    data = np.load(FIXTURE)
    w = slaney_mel_filters(CFG.n_mels, CFG.n_fft, CFG.sample_rate, CFG.f_min, CFG.f_max)
    assert np.abs(w.T - data["mel_filters"]).max() < 1e-7
    ours = log_mel(torch.from_numpy(data["waves"].astype(np.float64) / 32768.0), CFG).numpy()
    assert ours.shape == data["log_mel"].shape == (2, 200, 128)
    assert np.ptp(data["log_mel"]) > 60                    # the fixture spans > 60 dB
    assert np.abs(ours - data["log_mel"]).max() < LIBROSA_ATOL_DB
