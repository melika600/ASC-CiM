"""Compute reference log-mel features with the exact MLPerf Tiny / librosa calls.

Run in a throwaway environment that has librosa (NOT in ``ascim``):

    conda run -n adcheck python scripts/make_ad_librosa_fixture.py
    conda run -n adcheck python scripts/make_ad_librosa_fixture.py --data-root $ASCIM_DATA

Writes ``tests/fixtures/ad_librosa_logmel.npz`` with two synthetic int16
waveforms (seeded noise plus tones / a chirp), their librosa log-mel frames
``[50:250]``, the librosa mel filter matrix and the librosa version.
``tests/test_logmel.py`` compares the torch front end against it. With
``--data-root`` it also stores the names and log-mel frames (not the audio) of
four real ToyCar clips.

The librosa code below is ``file_load`` and ``file_to_vector_array`` (steps 02,
03 and 3b) of MLPerf Tiny ``anomaly_detection/common.py`` with the values of
``baseline.yaml``. This script imports only numpy, soundfile, librosa and the
standard library.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile

SAMPLE_RATE = 16000
N_MELS, N_FFT, HOP_LENGTH, POWER = 128, 1024, 512, 2.0   # baseline.yaml feature.*
N_SAMPLES = 136000                                        # 8.5 s -> 266 frames >= 250
REAL_CLIPS = ("train/normal_id_01_00000000.wav", "train/normal_id_07_00000999.wav",
              "test/normal_id_02_00000000.wav", "test/anomaly_id_04_00000000.wav")
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ad_librosa_logmel.npz"


def reference_log_mel(file_name: str) -> np.ndarray:
    """MLPerf Tiny common.py: file_load + file_to_vector_array steps 02, 03, 3b."""
    y, sr = librosa.load(file_name, sr=None, mono=False)
    mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                                     hop_length=HOP_LENGTH, n_mels=N_MELS,
                                                     power=POWER)
    log_mel_spectrogram = 20.0 / POWER * np.log10(mel_spectrogram + sys.float_info.epsilon)
    log_mel_spectrogram = log_mel_spectrogram[:, 50:250]
    return log_mel_spectrogram.T          # [frames, n_mels]


def synthetic_waves() -> np.ndarray:
    """Two int16 clips: noise + tones, and quiet noise + a 0-8 kHz chirp."""
    rng = np.random.default_rng(2020)
    t = np.arange(N_SAMPLES) / SAMPLE_RATE
    tones = 4000 * np.sin(2 * np.pi * 440 * t) + 2500 * np.sin(2 * np.pi * 3100 * t)
    chirp = 8000 * np.sin(2 * np.pi * (4000 / t[-1]) * t * t)
    waves = np.stack([rng.normal(0, 3000, N_SAMPLES) + tones,
                      rng.normal(0, 20, N_SAMPLES) + chirp])
    return np.clip(np.round(waves), -32768, 32767).astype(np.int16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=Path, default=None,
                        help="$ASCIM_DATA: also store the log-mel of four real ToyCar clips")
    args = parser.parse_args()
    waves = synthetic_waves()
    with tempfile.TemporaryDirectory() as tmp:
        features = []
        for i, wave in enumerate(waves):
            path = Path(tmp) / f"synthetic_{i}.wav"
            soundfile.write(path, wave, SAMPLE_RATE, subtype="PCM_16")
            features.append(reference_log_mel(str(path)))
    data = {
        "waves": waves, "log_mel": np.stack(features),
        "mel_filters": librosa.filters.mel(sr=SAMPLE_RATE, n_fft=N_FFT, n_mels=N_MELS),
        "librosa_version": np.array(librosa.__version__),
        "numpy_version": np.array(np.__version__),
    }
    if args.data_root is not None:
        base = args.data_root / "dcase2020_task2_toycar" / "ToyCar"
        data["real_names"] = np.array(REAL_CLIPS)
        data["real_log_mel"] = np.stack([reference_log_mel(str(base / n)) for n in REAL_CLIPS])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    print(f"librosa {librosa.__version__}: wrote {OUT} ({OUT.stat().st_size} bytes), "
          f"log_mel {data['log_mel'].shape} {data['log_mel'].dtype}")


if __name__ == "__main__":
    main()
