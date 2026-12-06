"""Small synthetic copy of the ToyCar layout for tests (no download needed)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import soundfile

from ascim.data.ad_config import AdConfig, load_ad_config

RATE = 16000
N_SAMPLES = 7000                       # 14 frames at hop 512
TRAIN_IDS = (1, 2, 3)
TEST_IDS = (1, 2)
TRAIN_PER_ID = 10                      # 30 clips -> 27 train, 3 validation
TEST_NORMAL, TEST_ANOMALY = 6, 5
# real front end, but frames 2..11 only: 10 frames -> 6 vectors of 5 x 128 = 640 per clip
SYNTH = {"dataset": {"train_ids": TRAIN_IDS, "test_ids": TEST_IDS},
         "features": {"frame_start": 2, "frame_stop": 12}}


def _clip(rng: np.random.Generator, machine_id: int, anomaly: bool) -> np.ndarray:
    t = np.arange(N_SAMPLES) / RATE
    x = 3000 * np.sin(2 * np.pi * (300 + 200 * machine_id) * t) + rng.normal(0, 300, N_SAMPLES)
    if anomaly:
        x += 6000 * np.sin(2 * np.pi * 5200 * t)
    return x.astype(np.int16)


def make_dataset(root: Path, seed: int = 0) -> None:
    """Write ``dcase2020_task2_toycar/ToyCar/{train,test}`` under ``root``.

    Train: 10 normal clips for IDs 1-3. Test: 6 normal and 5 anomaly clips for
    IDs 1-2, plus one clip of ID 9 and one misnamed file (both ignored).
    """
    rng = np.random.default_rng(seed)
    base = root / "dcase2020_task2_toycar" / "ToyCar"
    (base / "train").mkdir(parents=True)
    (base / "test").mkdir()

    def write(split: str, name: str, x: np.ndarray) -> None:
        soundfile.write(str(base / split / name), x, RATE, subtype="PCM_16")

    for machine_id in TRAIN_IDS:
        for i in range(TRAIN_PER_ID):
            write("train", f"normal_id_{machine_id:02d}_{i:08d}.wav", _clip(rng, machine_id, False))
    for machine_id in TEST_IDS:
        for i in range(TEST_NORMAL):
            write("test", f"normal_id_{machine_id:02d}_{i:08d}.wav", _clip(rng, machine_id, False))
        for i in range(TEST_ANOMALY):
            write("test", f"anomaly_id_{machine_id:02d}_{i:08d}.wav", _clip(rng, machine_id, True))
    write("test", "normal_id_09_00000000.wav", _clip(rng, 9, False))
    write("test", "notes.wav", _clip(rng, 1, False))


def synth_config(**changes: object) -> AdConfig:
    """The real ``configs/ad.yaml`` with the synthetic machine IDs and frames 2..11.

    ``changes`` are ``section__field=value`` overrides, e.g. ``features__n_mels=64``.
    """
    cfg = load_ad_config()
    overrides = {section: dict(fields) for section, fields in SYNTH.items()}
    for key, value in changes.items():
        section, field = key.split("__")
        overrides.setdefault(section, {})[field] = value
    return dataclasses.replace(
        cfg, **{s: dataclasses.replace(getattr(cfg, s), **f) for s, f in overrides.items()}
    )
