"""Tests for the KWS data pipeline on a small synthetic dataset.

Tests marked ``dataset`` need the real Speech Commands data under
``$ASCIM_DATA`` and are skipped otherwise.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ascim.data.audio import mix_background, scale_and_pad, time_shift
from ascim.data.kws_cache import (
    build_cache,
    cache_key,
    draw_augmentation,
    extract,
    open_cache,
    part_names,
    part_plan,
    verify_cache,
)
from ascim.data.kws_config import KwsConfig, data_root, kws_config_from_dict, load_kws_config
from ascim.data.kws_splits import KwsFiles, class_counts, compose, scan_files, speaker_of
from ascim.utils.config import ConfigError
from ascim.utils.provenance import REPO_ROOT
from tests.kws_synth import (
    EXCLUDED,
    NEG_CLIP,
    NOISE,
    OTHER,
    TARGET,
    ZERO_CLIP,
    make_dataset,
    synth_config,
)

SILENCE, UNKNOWN = 10, 11


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ascim_data")
    make_dataset(path)
    return path


@pytest.fixture(scope="module")
def cfg() -> KwsConfig:
    return synth_config()


@pytest.fixture(scope="module")
def files(cfg: KwsConfig, root: Path) -> KwsFiles:
    return scan_files(cfg, root)


@pytest.fixture(scope="module")
def cache(cfg: KwsConfig, root: Path, files: KwsFiles):  # noqa: ANN201
    built_cache, built = build_cache(cfg, root, files)
    assert built
    return built_cache


# ------------------------------- config ------------------------------- #
def test_real_config_values() -> None:
    cfg = load_kws_config()
    assert cfg.dataset.words == tuple(TARGET)
    assert cfg.dataset.label_names[10:] == ("silence", "unknown")
    assert (cfg.composition.mode, cfg.composition.data_seed) == ("balanced", 0)
    assert (cfg.composition.silence_percentage, cfg.composition.unknown_percentage) == (10.0, 10.0)
    f = cfg.features
    assert (f.sample_rate, f.window_samples, f.hop_samples, f.fft_length) == (16000, 480, 320, 512)
    assert (f.n_mels, f.f_min, f.f_max, f.log_offset, f.n_mfcc) == (40, 20.0, 4000.0, 1e-6, 10)
    a = cfg.augmentation
    assert (a.copies, a.background_frequency, a.background_volume, a.time_shift_ms) == (
        8, 0.8, 0.1, 100.0)
    assert cfg.normalization.mode == "per_coefficient"
    text = " ".join(cfg.deviations)
    for phrase in ("balanced", "85,511", "per clip", "Time shift", "redrawn",
                   "32 train clips with negative DC offset (max <= 0) excluded"):
        assert phrase in text
    assert len(cfg.deviations) == 6
    excluded = cfg.composition.excluded_clips
    assert len(excluded) == len(set(excluded)) == 32
    assert sum(c.split("/")[0] in TARGET for c in excluded) == 9  # 23 are unknown-pool clips


def test_invalid_config_and_missing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "kws.yaml").read_text())
    for section, key, value in (("composition", "mode", "random"),
                                ("composition", "excluded_clips", ["yes/a.wav", "yes/a.wav"]),
                                ("composition", "excluded_clips", ["a.wav"]),
                                ("audio", "scaling", "int16"),
                                ("features", "window", "hamming"),
                                ("augmentation", "background_volume", 2.0),
                                ("normalization", "mode", "per_input")):
        bad = {**raw, section: {**raw[section], key: value}}
        with pytest.raises(ConfigError):
            kws_config_from_dict(bad)
    with pytest.raises(ConfigError, match="unknown key"):
        kws_config_from_dict({**raw, "audio": {**raw["audio"], "extra": 1}})
    monkeypatch.delenv("ASCIM_DATA", raising=False)
    with pytest.raises(ConfigError, match="ASCIM_DATA is not set"):
        data_root(load_kws_config())
    monkeypatch.setenv("ASCIM_DATA", "/some/where")
    assert data_root(load_kws_config()) == Path("/some/where")


# -------------------------------- audio -------------------------------- #
def test_scale_and_pad_uses_the_signed_maximum() -> None:
    wave = scale_and_pad(np.array([100, -400, 200], dtype=np.int16), 5)
    np.testing.assert_allclose(wave, [0.5, -2.0, 1.0, 0.0, 0.0])  # divided by +200, not by 400


@pytest.mark.parametrize("samples", [[0, 0, 0], [-5, -1, -300], []])
def test_clip_with_non_positive_max_raises(samples: list[int]) -> None:
    with pytest.raises(ValueError, match=r"<= 0.*excluded_clips"):
        scale_and_pad(np.array(samples, dtype=np.int16), 4)


def test_time_shift_and_noise_mixing() -> None:
    clip = np.arange(1, 6, dtype=np.float32)
    np.testing.assert_array_equal(time_shift(clip, 2), [0, 0, 1, 2, 3])
    np.testing.assert_array_equal(time_shift(clip, -2), [3, 4, 5, 0, 0])
    assert time_shift(clip, 0) is clip
    noise = np.array([1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
    assert mix_background(clip, noise, 0.0) is clip
    np.testing.assert_allclose(mix_background(clip / 10, noise, 0.8),
                               np.clip(clip / 10 + 0.8 * noise, -1, 1))


# ---------------------------- splits and classes ---------------------------- #
def test_official_splits_have_no_speaker_overlap(files: KwsFiles) -> None:
    train = {speaker_of(r) for r in files.train}
    val = {speaker_of(r) for r in files.val}
    test = {speaker_of(r) for r in files.official_test}
    assert train and val and test
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(files.noise) == 6


def test_composed_parts_have_no_speaker_overlap(cfg: KwsConfig, files: KwsFiles) -> None:
    speakers = {}
    for part in ("train_clean", "train_aug1", "val", "test"):
        clips, _ = part_plan(cfg, files, part)
        speakers[part] = {c.speaker for c in clips if c.speaker is not None}
    assert not (speakers["train_clean"] | speakers["train_aug1"]) & speakers["val"]
    assert not (speakers["train_clean"] | speakers["train_aug1"]) & speakers["test"]
    assert not speakers["val"] & speakers["test"]
    # the test archive's word clips come from testing_list.txt
    words = {r for r in files.test if r.split("/")[0] in TARGET}
    assert words and words <= set(files.official_test)
    # silence sources are disjoint too
    train_noise = {c.rel_path for c in part_plan(cfg, files, "train_clean")[0]
                   if c.label == SILENCE}
    val_noise = {c.rel_path for c in part_plan(cfg, files, "val")[0] if c.label == SILENCE}
    assert val_noise == {"_background_noise_/running_tap.wav"} and not train_noise & val_noise


def test_balanced_class_counts(cfg: KwsConfig, files: KwsFiles) -> None:
    for split, n_speakers, extra in (("train", 10, 0), ("val", 3, 0)):
        clips = compose(cfg, files, split, seed=0)
        counts = class_counts(clips, 12)
        n_words = 10 * n_speakers + extra  # the all-zero "yes" clip is excluded
        expected = math.ceil(n_words * 0.10)
        assert sum(counts[:10]) == n_words
        assert counts[SILENCE] == counts[UNKNOWN] == expected
        assert counts[:10] == [n_speakers] * 9 + [n_speakers + extra]
        assert abs(counts[UNKNOWN] / len(clips) - 1 / 12) < 0.01  # 8.3 % of the set
        assert [c.label for c in clips] == sorted(c.label for c in clips)  # words, silence, unknown
        for c in clips:
            folder = c.rel_path.split("/")[0]
            if c.label < 10:
                assert folder == TARGET[c.label] and c.start is None
            elif c.label == UNKNOWN:
                assert folder in OTHER
            else:
                assert 0 <= c.start <= files.noise[c.rel_path.split("/")[1]] - 16000
    test = compose(cfg, files, "test", seed=0)
    assert class_counts(test, 12) == [3] * 10 + [4, 3 * len(OTHER)]


def test_sampling_is_seeded(cfg: KwsConfig, files: KwsFiles) -> None:
    a, b = compose(cfg, files, "train", 0), compose(cfg, files, "train", 0)
    c = compose(cfg, files, "train", 1)
    assert a == b
    ids = lambda clips, label: [x.clip_id for x in clips if x.label == label]  # noqa: E731
    assert ids(a, UNKNOWN) != ids(c, UNKNOWN) and ids(a, SILENCE) != ids(c, SILENCE)
    assert [x for x in a if x.label < 10] == [x for x in c if x.label < 10]
    assert class_counts(a, 12) == class_counts(c, 12)
    # the model seed plays no role: only data_seed (+ k) selects the data
    clean, _ = part_plan(cfg, files, "train_clean")
    aug1, params1 = part_plan(cfg, files, "train_aug1")
    aug2, params2 = part_plan(cfg, files, "train_aug2")
    assert clean == a and aug1 == c and aug2 == compose(cfg, files, "train", 2)
    assert params1 is not None and params2 is not None
    assert not np.array_equal(params1.volume, params2.volume)
    assert part_plan(cfg, files, "val")[0] == compose(cfg, files, "val", 0)


def test_mlperf_tfds_composition(root: Path, files: KwsFiles) -> None:
    cfg = synth_config(composition__mode="mlperf_tfds")
    train = class_counts(compose(cfg, files, "train", 0), 12)
    val = class_counts(compose(cfg, files, "val", 0), 12)
    chunks = lambda names: sum(len(range(0, files.noise[n] - 16000, 8000)) for n in names)  # noqa: E731
    assert train[UNKNOWN] == 10 * len(OTHER) and val[UNKNOWN] == 3 * len(OTHER)  # all unknown
    assert train[SILENCE] == chunks(NOISE[:-1]) and val[SILENCE] == chunks(["running_tap.wav"])
    assert compose(cfg, files, "train", 0) == compose(cfg, files, "train", 5)  # no sampling


# ------------------------------ augmentation ------------------------------ #
def test_augmentation_draws(files: KwsFiles) -> None:
    cfg = synth_config(augmentation__time_shift_ms=0.0)
    p = draw_augmentation(cfg, files, 2000, seed=1)
    assert np.all(p.shift == 0)  # 0 ms: no time shift, as in the reference
    assert 0.75 < np.mean(p.volume > 0) < 0.85 and p.volume.max() <= 0.1
    assert set(p.noise_file.tolist()) == set(range(5))
    q = draw_augmentation(cfg, files, 2000, seed=1)
    assert all(np.array_equal(getattr(p, f), getattr(q, f))
               for f in ("shift", "noise_file", "noise_offset", "volume"))
    shifted = draw_augmentation(synth_config(augmentation__time_shift_ms=100.0), files, 2000, 1)
    assert shifted.shift.min() >= -1600 and shifted.shift.max() <= 1600
    assert shifted.shift.min() < -1000 and shifted.shift.max() > 1000


def test_augmentation_changes_features_only_when_noise_is_mixed(files: KwsFiles) -> None:
    quiet = synth_config(augmentation__background_frequency=0.0, augmentation__time_shift_ms=0.0)
    clips, aug = part_plan(quiet, files, "train_aug1")
    words = [c for c in clips if c.label < 10][:12]
    assert aug is not None and np.all(aug.volume == 0)
    clean = extract(quiet, files, words)
    same = extract(quiet, files, words, aug.subset(list(range(12))))
    np.testing.assert_array_equal(clean, same)
    loud = synth_config(augmentation__background_frequency=1.0, augmentation__time_shift_ms=0.0)
    _, aug = part_plan(loud, files, "train_aug1")
    noisy = extract(loud, files, words, aug.subset(list(range(12))))
    assert np.abs(noisy - clean).max() > 0.1
    again = extract(loud, files, words, aug.subset(list(range(12))))
    np.testing.assert_array_equal(noisy, again)  # deterministic for a fixed seed


# --------------------------------- cache --------------------------------- #
def test_cache_contents(cfg: KwsConfig, cache, files: KwsFiles) -> None:  # noqa: ANN001
    assert part_names(cfg) == ["val", "test", "train_clean", "train_aug1", "train_aug2"]
    assert list(cache.meta["parts"]) == part_names(cfg)
    assert cache.directory.name == f"kws_{cache.key[:16]}" and cache.directory.parent.name == "cache"
    for part in part_names(cfg):
        loaded = cache.load(part)
        info = cache.meta["parts"][part]
        assert loaded.features.shape == (info["n"], 49, 10)
        assert loaded.features.dtype == torch.float32 and loaded.labels.dtype == torch.int64
        assert torch.isfinite(loaded.features).all()
        counts = torch.bincount(loaded.labels, minlength=12).tolist()
        assert counts == list(info["class_counts"].values())
        assert len(loaded.clip_ids) == info["n"]
        assert info["seed"] == {"train_aug1": 1, "train_aug2": 2}.get(part, 0)
    assert cache.train_part(0) == "train_aug1" and cache.train_part(1) == "train_aug2"
    assert cache.train_part(2) == "train_aug1"
    with pytest.raises(KeyError):
        cache.load("train_aug9")


def test_excluded_clips_are_in_no_part(cfg: KwsConfig, cache, files: KwsFiles) -> None:  # noqa: ANN001
    assert set(EXCLUDED) <= set(files.train)  # still in the official file list
    for part in part_names(cfg):
        assert not set(EXCLUDED) & set(cache.load(part).clip_ids)
    assert cache.meta["excluded_clips_present"] == {
        "train": sorted(EXCLUDED), "val": [], "testing_list": []}
    # exclusion happens before the unknown subset is drawn: NEG_CLIP is never in the pool,
    # in either composition mode, for any seed
    for mode in ("balanced", "mlperf_tfds"):
        mode_cfg = synth_config(composition__mode=mode)
        for seed in range(20):
            assert not set(EXCLUDED) & {c.clip_id for c in compose(mode_cfg, files, "train", seed)}
    tfds = synth_config(composition__mode="mlperf_tfds", composition__excluded_clips=())
    assert NEG_CLIP in {c.clip_id for c in compose(tfds, files, "train", 0)}


@pytest.mark.parametrize("clip", [ZERO_CLIP, NEG_CLIP])
def test_clip_with_non_positive_max_reaching_the_front_end_raises(files: KwsFiles,
                                                                   clip: str) -> None:
    cfg = synth_config(composition__mode="mlperf_tfds", composition__excluded_clips=())
    bad = [c for c in compose(cfg, files, "train", 0) if c.clip_id == clip]
    assert len(bad) == 1
    with pytest.raises(ValueError) as err:
        extract(cfg, files, bad)
    assert clip in str(err.value) and "<= 0" in str(err.value)
    only = synth_config(composition__mode="mlperf_tfds", composition__excluded_clips=tuple(
        c for c in EXCLUDED if c != clip))
    with pytest.raises(ValueError, match=clip):  # a whole-part extraction fails too, naming it
        extract(only, files, compose(only, files, "train", 0))


def test_normalization_uses_train_clean_only(cache) -> None:  # noqa: ANN001
    raw = cache.load("train_clean", normalize=False).features
    mean, std = cache.stats()
    assert mean.shape == std.shape == (10,)
    flat = raw.double().reshape(-1, 10)
    torch.testing.assert_close(mean.double(), flat.mean(0), atol=1e-4, rtol=0)
    torch.testing.assert_close(std.double(), flat.std(0), atol=1e-4, rtol=0)
    normalized = cache.load("train_clean").features.reshape(-1, 10)
    assert normalized.mean(0).abs().max() < 1e-3 and (normalized.std(0) - 1).abs().max() < 1e-3
    val_raw = cache.load("val", normalize=False).features
    torch.testing.assert_close(cache.load("val").features, (val_raw - mean) / std)
    stats = json.loads(cache.stats_path.read_text())
    assert stats["source"] == "train_clean" and stats["cache_key"] == cache.key


def test_cache_is_reused_and_invalidated(cfg: KwsConfig, root: Path, files: KwsFiles,
                                         cache, tmp_path: Path) -> None:  # noqa: ANN001
    again, built = build_cache(cfg, root, files)
    assert not built and again.directory == cache.directory and again.key == cache.key
    assert open_cache(cfg, root, files) is not None
    # any functional config change gives a new key (and no cache yet)
    changes = [{"features__n_mels": 32}, {"features__f_max": 3800.0},
               {"audio__clip_samples": 15000}, {"composition__data_seed": 1},
               {"composition__unknown_percentage": 20.0}, {"augmentation__time_shift_ms": 50.0},
               {"augmentation__copies": 3}]
    keys = {cache.key}
    for change in changes:
        other = synth_config(**change)
        key = cache_key(other, files)
        assert key not in keys, change
        keys.add(key)
        assert open_cache(other, root, files) is None
    # the deviations text is documentation: it does not change the key
    import dataclasses
    assert cache_key(dataclasses.replace(cfg, deviations=("x",)), files) == cache.key
    # a changed file list gives a new key and a rebuild
    copy = tmp_path / "data"
    shutil.copytree(root, copy, ignore=shutil.ignore_patterns("cache"))
    assert cache_key(cfg, scan_files(cfg, copy)) == cache.key
    extra = copy / "speech_commands_v0.02" / "yes" / "a0000000_nohash_7.wav"
    shutil.copy(copy / "speech_commands_v0.02" / "yes" / "a0000001_nohash_0.wav", extra)
    new_files = scan_files(cfg, copy)
    assert cache_key(cfg, new_files) != cache.key
    rebuilt, built = build_cache(synth_config(features__n_mels=32), copy, new_files)
    assert built and rebuilt.key != cache.key and rebuilt.directory != cache.directory
    assert rebuilt.load("val").features.shape[1:] == (49, 10)


def test_interrupted_cache_is_rebuilt(root: Path, files: KwsFiles) -> None:
    cfg = synth_config(augmentation__copies=1)
    first, built = build_cache(cfg, root, files)
    assert built
    (first.directory / "meta.json").unlink()  # as if the build had been interrupted
    assert open_cache(cfg, root, files) is None
    second, built = build_cache(cfg, root, files)
    assert built and second.key == first.key


def test_cached_features_match_fresh_extraction(cfg: KwsConfig, cache, files: KwsFiles) -> None:  # noqa: ANN001
    result = verify_cache(cfg, cache, files, n=100, seed=0)
    assert result["n"] >= 50 and result["atol"] == 1e-12
    assert result["n_match"] == result["n"] and result["max_abs_diff"] <= 1e-12
    twice = extract(cfg, files, part_plan(cfg, files, "val")[0])
    np.testing.assert_array_equal(twice, cache.load("val", normalize=False).features.numpy())


def test_prepare_script(root: Path, tmp_path: Path) -> None:
    config = tmp_path / "kws.yaml"
    raw = yaml.safe_load((REPO_ROOT / "configs" / "kws.yaml").read_text())
    raw["augmentation"]["copies"] = 2
    raw["composition"]["excluded_clips"] = list(EXCLUDED)
    config.write_text(yaml.safe_dump(raw))
    runs = tmp_path / "runs"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_kws.py"), "--config", str(config),
         "--runs-root", str(runs)],
        check=True, capture_output=True, env={**os.environ, "ASCIM_DATA": str(root)},
    )
    (run_dir,) = runs.iterdir()
    for name in ("config.yaml", "metrics.json", "summary_class_counts.csv",
                 "feature_stats.json", "report.md", "run.log", "env.json"):
        assert (run_dir / name).is_file(), name
    metrics = json.loads((run_dir / "metrics.json").read_text())
    resolved = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert resolved["cache_key"] == metrics["cache_key"]  # hash recorded in the provenance
    assert metrics["cache_check"]["n_match"] == metrics["cache_check"]["n"]
    assert metrics["checks"]["speaker_overlap_train_val"] == 0
    assert metrics["checks"]["speaker_overlap_train_test_archive"] == 0
    assert (metrics["checks"]["test_archive_word_clips"]
            == metrics["checks"]["test_archive_word_clips_in_testing_list"] == 30)
    assert metrics["parts"]["train_clean"]["class_counts"]["silence"] == 10
    assert [e["clip"] for e in metrics["excluded_clips"]] == sorted(EXCLUDED)
    assert {e["clip"]: (e["max"], e["min"]) for e in metrics["excluded_clips"]}[ZERO_CLIP] == (0, 0)
    report = (run_dir / "report.md").read_text()
    assert "Deviations from the MLPerf Tiny reference" in report and "85511 train" in report
    assert ZERO_CLIP in report and NEG_CLIP in report and "## Excluded clips" in report
    rows = (run_dir / "summary_class_counts.csv").read_text().splitlines()
    assert rows[0].startswith("part,seed,total,down") and len(rows) == 1 + 5


# --------------------------- real dataset (optional) --------------------------- #
def _real_root() -> Path | None:
    value = os.environ.get("ASCIM_DATA")
    if not value:
        return None
    path = Path(value).expanduser()
    return path if (path / "speech_commands_v0.02" / "validation_list.txt").is_file() else None


@pytest.mark.dataset
def test_real_dataset_matches_the_reference_split_sizes() -> None:
    real = _real_root()
    if real is None:
        pytest.skip("Speech Commands not found under $ASCIM_DATA")
    cfg = load_kws_config()
    files = scan_files(cfg, real)
    # MLPerf Tiny kws_util.py: 85511 train, 10102 validation, 4890 test (TFDS composition)
    import dataclasses
    tfds = dataclasses.replace(cfg, composition=dataclasses.replace(cfg.composition,
                                                                    mode="mlperf_tfds"))
    n_excluded = len(cfg.composition.excluded_clips)
    assert n_excluded == 32 and set(cfg.composition.excluded_clips) <= set(files.train)
    assert len(compose(tfds, files, "train", 0)) == 85511 - n_excluded  # deviation 6
    assert len(compose(tfds, files, "val", 0)) == 10102
    assert len(compose(cfg, files, "test", 0)) == 4890
    train = {speaker_of(r) for r in files.train}
    val = {speaker_of(r) for r in files.val}
    test = {speaker_of(r) for r in files.test} - {None}
    assert not train & val and not train & test and not val & test
    words = {r for r in files.test if r.split("/")[0] in cfg.dataset.words}
    assert words <= set(files.official_test)
    counts = class_counts(compose(cfg, files, "train", 0), 12)
    assert counts[10] == counts[11] == math.ceil(sum(counts[:10]) * 0.10)
