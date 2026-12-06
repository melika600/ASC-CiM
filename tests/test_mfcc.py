"""Tests for the MFCC front end."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.fft
import scipy.signal
import torch

from ascim.data.audio import scale_and_pad
from ascim.data.kws_config import load_kws_config
from ascim.data.mfcc import MfccConfig, dct_matrix, mel_weight_matrix, mfcc

CFG: MfccConfig = load_kws_config().features
FIXTURE = Path(__file__).parent / "fixtures" / "kws_tf_mfcc.npz"

# One absolute bound against the TensorFlow fixture, for all clips.
TF_ATOL = 1e-4


def _waves(n: int = 4, seed: int = 0) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(seed).uniform(-1, 1, (n, 16000)))


def test_shape_is_49_by_10() -> None:
    out = mfcc(_waves(3), CFG)
    assert out.shape == (3, 49, 10) and out.dtype == torch.float32
    assert CFG.n_frames(16000) == 49 and 49 * CFG.n_mfcc == 490
    assert CFG.n_frames(479) == 0 and CFG.n_frames(480) == 1 and CFG.n_frames(800) == 2


def test_short_clip_is_padded_to_49_frames() -> None:
    short = (np.random.default_rng(1).uniform(-1, 1, 9000) * 10000).astype(np.int16)
    wave = scale_and_pad(short, 16000)
    assert wave.shape == (16000,) and np.all(wave[9000:] == 0)
    out = mfcc(torch.from_numpy(wave)[None], CFG)
    assert out.shape == (1, 49, 10) and torch.isfinite(out).all()


def _reference(wave: np.ndarray) -> np.ndarray:
    """Independent numpy/scipy implementation of the same parameters."""
    window = scipy.signal.get_window("hann", 480, fftbins=True)
    frames = np.stack([wave[s: s + 480] for s in range(0, len(wave) - 480 + 1, 320)])
    magnitude = np.abs(np.fft.rfft(frames * window, n=512, axis=-1))
    mel_of = lambda hz: 1127.0 * math.log(1.0 + hz / 700.0)  # noqa: E731
    edges = np.linspace(mel_of(20.0), mel_of(4000.0), 42)
    weights = np.zeros((257, 40))
    for b in range(1, 257):  # DC bin (b = 0) stays zero
        m = mel_of(b * 8000.0 / 256)
        for j in range(40):
            lo, mid, hi = edges[j], edges[j + 1], edges[j + 2]
            weights[b, j] = max(0.0, min((m - lo) / (mid - lo), (hi - m) / (hi - mid)))
    log_mel = np.log(magnitude @ weights + 1e-6)
    return (scipy.fft.dct(log_mel, type=2, norm=None, axis=-1) / math.sqrt(2 * 40))[:, :10]


def test_matches_numpy_scipy_reference() -> None:
    waves = _waves(3, seed=2)
    ours = mfcc(waves, CFG).numpy()
    for i in range(3):
        np.testing.assert_allclose(ours[i], _reference(waves[i].numpy()), atol=1e-4, rtol=0)


def test_batch_and_single_extraction_agree() -> None:
    waves = _waves(5, seed=3)
    batch = mfcc(waves, CFG)
    for i in range(5):
        assert torch.allclose(batch[i], mfcc(waves[i: i + 1], CFG)[0], atol=1e-6, rtol=0)
    assert torch.equal(batch, mfcc(waves, CFG))


def test_mel_and_dct_matrices() -> None:
    mel = mel_weight_matrix(40, 257, 16000, 20.0, 4000.0)
    assert mel.shape == (257, 40) and np.all(mel[0] == 0) and mel.min() >= 0
    assert np.all(mel[129:] == 0)  # nothing above 4 kHz (bin 128)
    assert np.all(mel.sum(axis=0) > 0)
    dct = dct_matrix(40, 10)
    assert dct.shape == (40, 10)
    np.testing.assert_allclose(dct[:, 0], 2 / math.sqrt(80))  # k = 0: no extra 1/sqrt(2)


@pytest.mark.parametrize(
    "change",
    [{"window": "hamming"}, {"spectrum": "power"}, {"mel_scale": "slaney"}, {"dct": "ortho"},
     {"fft_length": 256}, {"n_mfcc": 41}],
)
def test_unsupported_parameters_are_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(CFG, **change)


# ----------------------- TensorFlow reference fixture ----------------------- #
@pytest.fixture(scope="module")
def tf_fixture() -> dict[str, np.ndarray]:
    if not FIXTURE.is_file():
        pytest.skip("tests/fixtures/kws_tf_mfcc.npz missing (scripts/make_kws_tf_fixture.py)")
    with np.load(FIXTURE) as data:
        return {k: data[k] for k in data.files}


def test_tf_fixture_settles_the_front_end_parameters(tf_fixture: dict[str, np.ndarray]) -> None:
    assert len(tf_fixture["clip_ids"]) >= 20
    assert int(tf_fixture["n_spectrogram_bins"]) == CFG.fft_length // 2 + 1 == 257  # FFT 512
    n = np.arange(480)
    np.testing.assert_allclose(tf_fixture["hann_window"],
                               0.5 - 0.5 * np.cos(2 * np.pi * n / 480), atol=1e-6)  # periodic
    np.testing.assert_allclose(tf_fixture["mel_matrix"],
                               mel_weight_matrix(40, 257, 16000, 20.0, 4000.0), atol=1e-5)
    assert np.all(tf_fixture["mel_matrix"][0] == 0)  # DC bin excluded
    assert tf_fixture["mfcc"].shape[1:] == (49, 10)
    lengths = tf_fixture["lengths"]
    assert lengths.min() < 16000  # a clip shorter than 1 s is included


def test_matches_tf_fixture(tf_fixture: dict[str, np.ndarray]) -> None:
    """The torch front end matches TensorFlow within 1e-4 absolute on all 20 real clips.

    Why not tighter: TensorFlow computes in float32 and we compute in float64.
    The log of a small mel energy amplifies TF's float32 round-off; running our
    own front end in float32 gives differences of the same size against our
    float64 result. Observed maxima against TF 2.21 (real-clip fixture):
    full-length word/unknown clips 5.25e-5 (``no/03401e93_nohash_0.wav``, the
    clip with the quietest mel bin; the other 13 are <= 4.79e-5), zero-padded
    short clips 6.2e-6, silence clip 2.5e-6.
    """
    assert str(tf_fixture["source"]) == "real"
    waves = np.stack([scale_and_pad(w[:n], 16000)
                      for w, n in zip(tf_fixture["waves"], tf_fixture["lengths"], strict=True)])
    ours = mfcc(torch.from_numpy(waves), CFG).numpy()
    for i, clip_id in enumerate(tf_fixture["clip_ids"].tolist()):
        diff = float(np.max(np.abs(ours[i] - tf_fixture["mfcc"][i])))
        assert diff <= TF_ATOL, f"{clip_id}: max abs diff {diff:.3g} > {TF_ATOL}"
