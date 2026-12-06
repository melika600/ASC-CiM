"""Speech Commands file lists, official splits and the 12-class composition.

Splits:
- train / validation: main archive, with the official ``validation_list.txt``
  and ``testing_list.txt`` (files in ``testing_list.txt`` are in neither).
- test: the separate balanced test-set archive (the TFDS/MLPerf test split).

Composition modes (``composition.mode``):
- ``balanced``: all target-word clips, plus silence and unknown clips, each
  ceil(percentage × word count / 100), drawn with a seed.
- ``mlperf_tfds``: as the TFDS builder — every non-target word is unknown and
  the noise files are cut into 1 s chunks at a fixed hop.

Clips listed in ``composition.excluded_clips`` are removed from train and
validation in both modes, BEFORE the unknown subset is drawn, so the
``balanced`` percentages apply to the remaining clips.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ascim.data.audio import wav_frames
from ascim.data.kws_config import KwsConfig

TEST_SILENCE_DIR = "_silence_"
TEST_UNKNOWN_DIR = "_unknown_"
SPLIT_CODES = {"train": 0, "val": 1, "test": 2}


@dataclass(frozen=True)
class Clip:
    """One example: a whole WAV file or a 1 s chunk of a noise file.

    ``source`` is ``"main"`` or ``"test"`` (which archive ``rel_path`` is in);
    ``start`` is the first sample of a noise chunk, else ``None``.
    """

    clip_id: str
    source: str
    rel_path: str
    label: int
    start: int | None
    speaker: str | None


@dataclass(frozen=True)
class KwsFiles:
    """Scan result of both archives."""

    main_dir: Path
    test_dir: Path
    train: tuple[str, ...]        # word clips "word/file.wav" in the official train split
    val: tuple[str, ...]
    official_test: tuple[str, ...]
    noise: dict[str, int]         # noise file name -> number of samples
    test: tuple[str, ...]         # "folder/file.wav" in the test archive

    def path(self, clip: Clip) -> Path:
        """Absolute path of a clip's WAV file."""
        return (self.main_dir if clip.source == "main" else self.test_dir) / clip.rel_path

    def file_list_hash(self) -> str:
        """SHA-256 over every file name found (both archives) and the noise lengths."""
        h = hashlib.sha256()
        for group in (self.train, self.val, self.official_test, self.test):
            h.update(("\n".join(group) + "\n--\n").encode())
        h.update(repr(sorted(self.noise.items())).encode())
        return h.hexdigest()


def speaker_of(rel_path: str) -> str | None:
    """Speaker ID of a word clip: the file-name part before ``_nohash_``."""
    name = rel_path.rsplit("/", 1)[-1]
    return name.split("_nohash_")[0] if "_nohash_" in name else None


def _read_list(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; is the dataset downloaded and extracted?")
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def scan_files(cfg: KwsConfig, root: Path) -> KwsFiles:
    """List the WAV files of both archives and assign the official splits."""
    ds = cfg.dataset
    main_dir, test_dir = root / ds.train_dir, root / ds.test_dir
    val_list = _read_list(main_dir / "validation_list.txt")
    test_list = _read_list(main_dir / "testing_list.txt")
    train: list[str] = []
    val: list[str] = []
    official_test: list[str] = []
    noise: dict[str, int] = {}
    for wav in sorted(main_dir.glob("*/*.wav")):
        rel = f"{wav.parent.name}/{wav.name}"
        if wav.parent.name == ds.background_dir:
            noise[wav.name] = wav_frames(wav)
        elif rel in val_list:
            val.append(rel)
        elif rel in test_list:
            official_test.append(rel)
        else:
            train.append(rel)
    if not test_dir.is_dir():
        raise FileNotFoundError(f"{test_dir} not found; is the test-set archive extracted?")
    test = [f"{w.parent.name}/{w.name}" for w in sorted(test_dir.glob("*/*.wav"))]
    if not train or not val or not test or not noise:
        raise FileNotFoundError(f"no WAV files found under {main_dir} / {test_dir}")
    if ds.validation_noise_file not in noise:
        raise FileNotFoundError(
            f"validation noise file {ds.validation_noise_file!r} not in {main_dir / ds.background_dir}"
        )
    return KwsFiles(main_dir, test_dir, tuple(train), tuple(val), tuple(official_test),
                    noise, tuple(test))


def noise_files(cfg: KwsConfig, files: KwsFiles, split: str) -> list[str]:
    """Noise files that feed ``split``: the validation file, or all the others."""
    held_out = cfg.dataset.validation_noise_file
    if split == "val":
        return [held_out]
    return sorted(name for name in files.noise if name != held_out)


def _rng(seed: int, split: str, purpose: int) -> np.random.Generator:
    return np.random.default_rng([seed, SPLIT_CODES[split], purpose])


def compose(cfg: KwsConfig, files: KwsFiles, split: str, seed: int) -> list[Clip]:
    """Return the clips of ``split`` (``"train"``, ``"val"`` or ``"test"``).

    ``seed`` selects the unknown subset and the silence offsets in
    ``balanced`` mode; it is ignored for ``test`` and in ``mlperf_tfds`` mode.
    Order: target words, silence, unknown.
    """
    ds, comp = cfg.dataset, cfg.composition
    label_of = {word: i for i, word in enumerate(ds.words)}
    if split == "test":
        clips = []
        for rel in files.test:
            folder = rel.split("/", 1)[0]
            if folder == TEST_SILENCE_DIR:
                label = ds.silence_label
            else:
                label = label_of.get(folder, ds.unknown_label)
            clips.append(Clip(f"test:{rel}", "test", rel, label, None, speaker_of(rel)))
        return clips

    excluded = set(comp.excluded_clips)
    rels = [r for r in (files.train if split == "train" else files.val) if r not in excluded]
    words = [r for r in rels if r.split("/", 1)[0] in label_of]
    pool = [r for r in rels if r.split("/", 1)[0] not in label_of]
    sources = noise_files(cfg, files, split)
    clip_len = cfg.audio.clip_samples
    silence: list[tuple[str, int]] = []
    if comp.mode == "balanced":
        n_unknown = min(len(pool), math.ceil(len(words) * comp.unknown_percentage / 100))
        n_silence = math.ceil(len(words) * comp.silence_percentage / 100)
        picked = _rng(seed, split, 0).choice(len(pool), size=n_unknown, replace=False)
        unknown = [pool[i] for i in sorted(picked.tolist())]
        rng = _rng(seed, split, 1)
        which = rng.integers(0, len(sources), size=n_silence)
        offsets = rng.random(n_silence)
        for w, u in zip(which.tolist(), offsets.tolist(), strict=True):
            name = sources[w]
            silence.append((name, int(u * (files.noise[name] - clip_len))))
    else:  # mlperf_tfds
        unknown = pool
        for name in sources:
            silence += [(name, start) for start in
                        range(0, files.noise[name] - clip_len, comp.tfds_silence_hop_samples)]

    clips = [Clip(r, "main", r, label_of[r.split("/", 1)[0]], None, speaker_of(r)) for r in words]
    clips += [Clip(f"{ds.background_dir}/{name}@{start}", "main",
                   f"{ds.background_dir}/{name}", ds.silence_label, start, None)
              for name, start in silence]
    clips += [Clip(r, "main", r, ds.unknown_label, None, speaker_of(r)) for r in unknown]
    return clips


def excluded_present(cfg: KwsConfig, files: KwsFiles) -> dict[str, list[str]]:
    """Excluded clips that exist in the main archive, by official split."""
    excluded = set(cfg.composition.excluded_clips)
    return {split: [r for r in rels if r in excluded]
            for split, rels in (("train", files.train), ("val", files.val),
                                ("testing_list", files.official_test))}


def class_counts(clips: list[Clip], n_classes: int) -> list[int]:
    """Number of clips per label."""
    counts = [0] * n_classes
    for clip in clips:
        counts[clip.label] += 1
    return counts
