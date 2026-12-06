"""Small synthetic copy of the Speech Commands layout for tests (no download needed)."""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import numpy as np
import soundfile

from ascim.data.kws_config import KwsConfig, load_kws_config

RATE = 16000
TARGET = ["down", "go", "left", "no", "off", "on", "right", "stop", "up", "yes"]
OTHER = ["bed", "cat", "tree", "happy"]
TRAIN_SPEAKERS = [f"a{i:07x}" for i in range(10)]
VAL_SPEAKERS = [f"b{i:07x}" for i in range(3)]
TEST_SPEAKERS = [f"c{i:07x}" for i in range(3)]
NOISE = ["doing_the_dishes.wav", "dude_miaowing.wav", "exercise_bike.wav",
         "pink_noise.wav", "white_noise.wav", "running_tap.wav"]
# Two train clips whose maximum is <= 0; both are in the synthetic excluded_clips list.
ZERO_CLIP = f"yes/{TRAIN_SPEAKERS[0]}_nohash_9.wav"  # target word, all zeros
NEG_CLIP = f"bed/{TRAIN_SPEAKERS[0]}_nohash_9.wav"   # unknown pool, negative DC offset
EXCLUDED = (ZERO_CLIP, NEG_CLIP)


def _write(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    soundfile.write(str(path), samples.astype(np.int16), RATE, subtype="PCM_16")


def make_dataset(root: Path, seed: int = 0) -> None:
    """Write both archives' directory layout under ``root``."""
    rng = np.random.default_rng(seed)
    main = root / "speech_commands_v0.02"
    test = root / "speech_commands_test_set_v0.02"
    t = np.arange(RATE) / RATE
    lists: dict[str, list[str]] = {"val": [], "test": []}
    for w, word in enumerate(TARGET + OTHER):
        for split, speakers in (("train", TRAIN_SPEAKERS), ("val", VAL_SPEAKERS),
                                ("test", TEST_SPEAKERS)):
            for s, speaker in enumerate(speakers):
                n = RATE if (w + s) % 5 else 11000  # some clips shorter than 1 s
                tone = np.sin(2 * np.pi * (200 + 150 * w + 13 * s) * t[:n])
                x = (tone + 0.3 * rng.standard_normal(n)) * rng.uniform(2000, 20000)
                rel = f"{word}/{speaker}_nohash_0.wav"
                _write(main / rel, x)
                if split != "train":
                    lists[split].append(rel)
                if split == "test":
                    folder = word if word in TARGET else "_unknown_"
                    name = rel.split("/")[1] if word in TARGET else f"{word}_{rel.split('/')[1]}"
                    shutil.copy(main / rel, test / folder / name) if (test / folder).exists() \
                        else _write(test / folder / name, x)
    _write(main / ZERO_CLIP, np.zeros(RATE))
    _write(main / NEG_CLIP, -3000 + 1000 * np.sin(2 * np.pi * 300 * t))
    for i, name in enumerate(NOISE):
        _write(main / "_background_noise_" / name,
               rng.standard_normal(RATE * 3 + 4000 * i) * (3000 + 500 * i))
    for i in range(4):
        _write(test / "_silence_" / f"silence_{i}.wav", rng.standard_normal(RATE) * 300)
    (main / "validation_list.txt").write_text("\n".join(lists["val"]) + "\n")
    (main / "testing_list.txt").write_text("\n".join(lists["test"]) + "\n")


def synth_config(**changes: object) -> KwsConfig:
    """The real ``configs/kws.yaml`` with 2 augmented copies (faster tests) and the
    synthetic excluded clips (``EXCLUDED``).

    ``changes`` are ``section__field=value`` overrides, e.g.
    ``features__n_mels=32`` or ``composition__mode="mlperf_tfds"``.
    """
    cfg = load_kws_config()
    overrides: dict[str, dict[str, object]] = {"augmentation": {"copies": 2},
                                               "composition": {"excluded_clips": EXCLUDED}}
    for key, value in changes.items():
        section, field = key.split("__")
        overrides.setdefault(section, {})[field] = value
    return dataclasses.replace(
        cfg, **{s: dataclasses.replace(getattr(cfg, s), **f) for s, f in overrides.items()}
    )
