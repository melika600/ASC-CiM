"""Compute reference MFCCs with the exact MLPerf Tiny / TensorFlow calls.

Run in a throwaway environment that has TensorFlow (NOT in ``ascim``):

    conda run -n tfcheck python scripts/make_kws_tf_fixture.py
    conda run -n tfcheck python scripts/make_kws_tf_fixture.py --data-root $ASCIM_DATA

Writes ``tests/fixtures/kws_tf_mfcc.npz`` with the clip IDs, the int16
waveforms, the TF MFCCs, the TF mel matrix and the TF version.
``tests/test_mfcc.py`` compares the torch front end against it.

Without ``--data-root`` the 20 clips are synthetic (seeded); with it they are
real Speech Commands clips (12 from the test archive, one per class including
silence, and 8 from the main archive including the shortest ones).

The TF code below is the ``feature_type == "mfcc"`` branch of
``get_preprocess_audio_func`` in MLPerf Tiny ``get_dataset.py`` (no training
augmentation), with the defaults of ``kws_util.py``. This script imports only
numpy, TensorFlow and the standard library.
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
import tensorflow as tf

SAMPLE_RATE = 16000
DESIRED_SAMPLES = 16000          # sample_rate * clip_duration_ms / 1000
WINDOW_SIZE_SAMPLES = 480        # sample_rate * window_size_ms (30) / 1000
WINDOW_STRIDE_SAMPLES = 320      # sample_rate * window_stride_ms (20) / 1000
DCT_COEFFICIENT_COUNT = 10
SPECTROGRAM_LENGTH = 1 + (DESIRED_SAMPLES - WINDOW_SIZE_SAMPLES) // WINDOW_STRIDE_SAMPLES
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "kws_tf_mfcc.npz"


def reference_mfcc(audio_int16: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """MLPerf Tiny get_dataset.py, mfcc branch, is_training=False."""
    wav_decoder = tf.cast(tf.constant(audio_int16), tf.float32)
    wav_decoder = wav_decoder / tf.reduce_max(wav_decoder)
    wav_decoder = tf.pad(wav_decoder, [[0, DESIRED_SAMPLES - tf.shape(wav_decoder)[-1]]])
    scaled_foreground = tf.multiply(wav_decoder, tf.constant(1, dtype=tf.float32))
    time_shift_padding_placeholder_ = tf.constant([[2, 2]], tf.int32)
    time_shift_offset_placeholder_ = tf.constant([2], tf.int32)
    padded_foreground = tf.pad(scaled_foreground, time_shift_padding_placeholder_, mode="CONSTANT")
    sliced_foreground = tf.slice(padded_foreground, time_shift_offset_placeholder_,
                                 [DESIRED_SAMPLES])

    stfts = tf.signal.stft(sliced_foreground, frame_length=WINDOW_SIZE_SAMPLES,
                           frame_step=WINDOW_STRIDE_SAMPLES, fft_length=None,
                           window_fn=tf.signal.hann_window)
    spectrograms = tf.abs(stfts)
    num_spectrogram_bins = stfts.shape[-1]
    lower_edge_hertz, upper_edge_hertz, num_mel_bins = 20.0, 4000.0, 40
    linear_to_mel_weight_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins, num_spectrogram_bins, SAMPLE_RATE, lower_edge_hertz, upper_edge_hertz)
    mel_spectrograms = tf.tensordot(spectrograms, linear_to_mel_weight_matrix, 1)
    log_mel_spectrograms = tf.math.log(mel_spectrograms + 1e-6)
    mfccs = tf.signal.mfccs_from_log_mel_spectrograms(
        log_mel_spectrograms)[..., :DCT_COEFFICIENT_COUNT]
    mfccs = tf.reshape(mfccs, [SPECTROGRAM_LENGTH, DCT_COEFFICIENT_COUNT])
    return mfccs.numpy(), linear_to_mel_weight_matrix.numpy(), int(num_spectrogram_bins)


def synthetic_clips() -> list[tuple[str, np.ndarray]]:
    """20 seeded int16 clips: tones, chirps, speech-like bursts, noise, short and quiet clips."""
    rng = np.random.default_rng(0)
    t = np.arange(DESIRED_SAMPLES) / SAMPLE_RATE
    clips: list[tuple[str, np.ndarray]] = []

    def add(name: str, x: np.ndarray, peak: float) -> None:
        x = x / np.max(np.abs(x)) * peak
        clips.append((f"syn_{len(clips):02d}_{name}", np.round(x).astype(np.int16)))

    for f0 in (110.0, 440.0, 1000.0, 3500.0, 6000.0):
        add(f"tone_{int(f0)}hz", np.sin(2 * np.pi * f0 * t), 20000)
    for f0, f1 in ((100.0, 4000.0), (3000.0, 200.0), (50.0, 7900.0)):
        phase = 2 * np.pi * (f0 * t + (f1 - f0) * t**2 / 2)
        add(f"chirp_{int(f0)}_{int(f1)}", np.sin(phase), 15000)
    for i in range(6):  # speech-like: harmonic bursts with an envelope, plus noise
        f0 = rng.uniform(90, 250)
        centre, width = rng.uniform(0.3, 0.7), rng.uniform(0.08, 0.25)
        envelope = np.exp(-0.5 * ((t - centre) / width) ** 2)
        voiced = sum(np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6.28)) / h
                     for h in range(1, 20))
        add(f"burst_{i}", envelope * voiced + 0.02 * rng.standard_normal(t.size),
            rng.uniform(3000, 30000))
    add("white_noise", rng.standard_normal(t.size), 12000)
    add("pink_like_noise", np.cumsum(rng.standard_normal(t.size)) * 0.01
        + rng.standard_normal(t.size), 9000)
    add("silence_low_noise", rng.standard_normal(t.size), 40)        # silence clip
    add("silence_hum", np.sin(2 * np.pi * 60 * t) + 0.3 * rng.standard_normal(t.size), 120)
    short = np.sin(2 * np.pi * 700 * t[:9000]) * np.hanning(9000)
    add("short_9000_samples", short, 18000)                           # shorter than 1 s
    add("short_12345_samples", rng.standard_normal(12345), 8000)      # shorter than 1 s
    assert len(clips) == 20
    return clips


def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (SAMPLE_RATE, 1, 2), path
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").copy()


def real_clips(root: Path) -> list[tuple[str, np.ndarray]]:
    """12 test-archive clips (first of each class folder) + 8 'yes' clips (4 smallest, 4 first)."""
    test_dir = root / "speech_commands_test_set_v0.02"
    main_dir = root / "speech_commands_v0.02"
    paths = [sorted(folder.glob("*.wav"))[0] for folder in sorted(test_dir.iterdir())
             if folder.is_dir()]
    yes = sorted((main_dir / "yes").glob("*.wav"))
    smallest = sorted(yes, key=lambda p: (p.stat().st_size, p.name))[:4]
    paths += smallest + [p for p in yes if p not in smallest][:4]
    clips = [(f"{p.parent.parent.name}/{p.parent.name}/{p.name}", _read_wav(p)) for p in paths]
    assert any(len(x) < DESIRED_SAMPLES for _, x in clips), "no clip shorter than 1 s"
    assert any("_silence_" in name for name, _ in clips), "no silence clip"
    return [(n, x) for n, x in clips if x.max() > 0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=None,
                        help="use real clips from this ASCIM_DATA directory")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    clips = real_clips(args.data_root) if args.data_root else synthetic_clips()
    waves = np.zeros((len(clips), DESIRED_SAMPLES), dtype=np.int16)
    lengths = np.zeros(len(clips), dtype=np.int64)
    mfccs = np.zeros((len(clips), SPECTROGRAM_LENGTH, DCT_COEFFICIENT_COUNT), dtype=np.float32)
    mel = None
    bins = 0
    for i, (_, x) in enumerate(clips):
        lengths[i] = len(x)
        waves[i, : len(x)] = x
        mfccs[i], mel, bins = reference_mfcc(x)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, clip_ids=np.array([name for name, _ in clips]), waves=waves, lengths=lengths,
        mfcc=mfccs, mel_matrix=mel, n_spectrogram_bins=np.int64(bins),
        hann_window=tf.signal.hann_window(WINDOW_SIZE_SAMPLES).numpy(),
        tf_version=np.array(tf.__version__),
        source=np.array("real" if args.data_root else "synthetic"),
    )
    print(f"TF {tf.__version__}: {len(clips)} clips, {bins} spectrogram bins "
          f"(fft_length {2 * (bins - 1)}), wrote {args.out}")


if __name__ == "__main__":
    main()
