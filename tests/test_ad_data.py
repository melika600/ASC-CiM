"""Tests for the AD data pipeline on a small synthetic dataset."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from ascim.data.ad_cache import (
    build_cache,
    cache_key,
    frame_weights,
    open_cache,
    vector_statistics,
    verify_cache,
    weighted_kth,
)
from ascim.data.ad_config import ad_config_from_dict, data_root, load_ad_config
from ascim.data.ad_splits import clip_counts, scan_files, train_split
from ascim.data.logmel import to_vectors
from ascim.utils.config import ConfigError, load_hardware, load_models, load_workloads
from ascim.utils.provenance import REPO_ROOT
from tests.ad_synth import TEST_ANOMALY, TEST_NORMAL, TRAIN_PER_ID, make_dataset, synth_config


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ascim_data_ad")
    make_dataset(path)
    return path


def test_config_follows_the_reference() -> None:
    cfg = load_ad_config()
    assert cfg.dataset.train_ids == (1, 2, 3, 4, 5, 6, 7) and cfg.dataset.test_ids == (1, 2, 3, 4)
    assert [name for name, _ in cfg.dataset.archives] == ["dev", "additional_train"]
    assert "3678171" in cfg.dataset.dev_url and "3727685" in cfg.dataset.additional_train_url
    assert cfg.split.validation_fraction == 0.1 and cfg.normalization.mode == "per_mel_bin"
    assert cfg.features.n_inputs == load_models(load_hardware())["ae_640"].layers[0].n_in == 640
    workload = load_workloads(load_models(load_hardware()))["ae_640"]
    assert workload.passes_per_inference == 1


def test_invalid_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "ad.yaml").read_text())
    for section, key, value in (("dataset", "train_ids", []), ("dataset", "test_ids", [1, 1]),
                                ("split", "validation_fraction", 1.0),
                                ("split", "validation_mode", "random"),
                                ("normalization", "mode", "per_feature"),
                                ("features", "log", "natural")):
        bad = {**raw, section: {**raw[section], key: value}}
        with pytest.raises(ConfigError):
            ad_config_from_dict(bad)
    with pytest.raises(ConfigError, match="expected exactly the sections"):
        ad_config_from_dict({k: v for k, v in raw.items() if k != "split"})
    monkeypatch.delenv("ASCIM_DATA", raising=False)
    with pytest.raises(ConfigError, match="ASCIM_DATA is not set"):
        data_root(load_ad_config())


def test_scan_counts_and_order(root: Path) -> None:
    files = scan_files(synth_config(), root)
    counts = clip_counts(files)
    assert counts["train"] == {i: {"normal": TRAIN_PER_ID, "anomaly": 0} for i in (1, 2, 3)}
    assert counts["test"] == {i: {"normal": TEST_NORMAL, "anomaly": TEST_ANOMALY} for i in (1, 2)}
    assert [c.name for c in files.train] == sorted(c.name for c in files.train)
    # test order: per machine ID, normal clips then anomaly clips (common.py)
    assert [(c.machine_id, c.label) for c in files.test] == sorted(
        (c.machine_id, c.label) for c in files.test)
    assert sorted(files.ignored) == ["test/normal_id_09_00000000.wav", "test/notes.wav"]
    with pytest.raises(FileNotFoundError, match="download_ad.py"):
        scan_files(synth_config(), root / "missing")
    with pytest.raises(FileNotFoundError, match="no clips of machine IDs"):
        scan_files(synth_config(dataset__test_ids=(7,)), root)


def test_anomaly_clip_in_train_is_an_error(root: Path, tmp_path: Path) -> None:
    copy = tmp_path / "data"
    shutil.copytree(root, copy)
    train = copy / "dcase2020_task2_toycar" / "ToyCar" / "train"
    shutil.copy(train / "normal_id_01_00000000.wav", train / "anomaly_id_01_00000000.wav")
    with pytest.raises(ValueError, match="anomaly clips"):
        scan_files(synth_config(), copy)


def test_train_split_is_the_keras_tail() -> None:
    assert train_split(7000, 196, 0.1) == (6300, 700)     # the real data: last 700 clips validate
    assert train_split(30, 6, 0.1) == (27, 3)
    assert train_split(30, 6, 0.0) == (30, 0)
    with pytest.raises(ValueError, match="splits inside a clip"):
        train_split(7, 6, 0.1)


def test_frame_weights_and_statistics_equal_the_expanded_vectors() -> None:
    rng = np.random.default_rng(0)
    for n_frames, per_vector in ((10, 5), (6, 5), (9, 1), (5, 5)):
        frames = rng.normal(3.0, 2.0, (4, n_frames, 3)).astype(np.float32)
        vectors = to_vectors(torch.from_numpy(frames), per_vector).double()
        expanded = vectors.reshape(-1, per_vector, 3).reshape(-1, 3)        # one row per frame use
        weights = frame_weights(n_frames, per_vector)
        assert weights.sum() == (n_frames - per_vector + 1) * per_vector
        mean, std = vector_statistics(frames, per_vector)
        assert np.allclose(mean, expanded.mean(dim=0).numpy(), atol=1e-12)
        assert np.allclose(std, expanded.std(dim=0).numpy(), atol=1e-12)
        values = np.abs(frames).reshape(-1)
        full = np.broadcast_to(weights[None, :, None], frames.shape).reshape(-1)
        for percentile in (50.0, 99.9, 100.0):
            flat = expanded.abs().flatten().float()
            k = max(1, int(round(percentile / 100 * flat.numel())))
            assert weighted_kth(values, full, percentile) == float(flat.kthvalue(k).values)


def test_cache_build_reuse_and_contents(root: Path) -> None:
    cfg = synth_config()
    files = scan_files(cfg, root)
    cache, built = build_cache(cfg, root, files)
    assert built and cache.directory.name == f"ad_{cache.key[:16]}"
    assert build_cache(cfg, root, files)[1] is False and open_cache(cfg, root, files) is not None
    split = cache.meta["split"]
    assert (split["train_clips"], split["val_clips"], split["test_clips"]) == (27, 3, 22)
    assert split["train_vectors"] == 27 * 6 and split["val_first_clip"] == files.train[27].name
    train, val, test = (cache.load(p, "none") for p in ("train", "val", "test"))
    assert train.frames.shape == (27, 10, 128) and val.frames.shape == (3, 10, 128)
    assert train.frames.dtype == torch.float32 and test.frames.shape == (22, 10, 128)
    assert train.clip_names + val.clip_names == tuple(c.name for c in files.train)
    assert set(val.machine_ids.tolist()) == {3} and train.labels.sum() == 0
    assert test.labels.tolist() == [c.label for c in files.test]
    assert test.machine_ids.tolist() == [c.machine_id for c in files.test]
    check = verify_cache(cfg, cache, files, n=10)
    assert check["n"] == 10 and check["n_match"] == 10

    # statistics come from the training vectors only, and normalize them to mean 0, std 1
    stats = json.loads(cache.stats_path.read_text())
    assert stats["n_clips"] == 27 and stats["n_vectors"] == 162 and len(stats["mean"]) == 128
    vectors = to_vectors(cache.load("train").frames, 5).double().reshape(-1, 5, 128)
    assert torch.allclose(vectors.mean(dim=(0, 1)), torch.zeros(128, dtype=torch.float64),
                          atol=1e-4)
    assert torch.allclose(vectors.reshape(-1, 128).std(dim=0),
                          torch.ones(128, dtype=torch.float64), atol=1e-4)
    with pytest.raises(KeyError):
        cache.load("train_clean")
    with pytest.raises(ValueError):
        cache.load("train", "per_feature")

    clip = cache.input_clip(99.9)
    flat = to_vectors(cache.load("train").frames, 5).abs()
    k = max(1, int(round(0.999 * flat.numel())))
    assert clip["global"] == float(flat.flatten().kthvalue(k).values)
    assert len(clip["per_mel_bin"]) == 128 and max(clip["per_mel_bin"]) >= clip["global"]
    assert json.loads(cache.stats_path.read_text())["abs_percentiles"]["99.9"] == clip


def test_cache_key(root: Path) -> None:
    cfg = synth_config()
    files = scan_files(cfg, root)
    key = cache_key(cfg, files)
    assert cache_key(synth_config(), files) == key
    assert cache_key(synth_config(normalization__mode="none"), files) == key   # load-time option
    for change in ({"features__n_mels": 64}, {"features__frame_start": 3},
                   {"split__validation_fraction": 0.2}, {"audio__sample_rate": 22050}):
        try:
            other = synth_config(**change)
        except ValueError:
            continue
        assert cache_key(other, files) != key, change
    fewer = scan_files(synth_config(dataset__test_ids=(1,)), root)
    assert cache_key(synth_config(dataset__test_ids=(1,)), fewer) != key


def test_global_normalization_and_frame_count_variants(root: Path) -> None:
    cfg = synth_config()
    cache, _ = build_cache(cfg, root)
    before = json.loads(cache.stats_path.read_text())
    per_bin = cache.load("train").frames
    # global: one mean and std over all bins of the training vectors
    mean, std = cache.stats("global")
    assert mean.ndim == 0 and std.ndim == 0
    vectors = to_vectors(cache.load("train", "none").frames, 5).double()
    assert float(mean) == pytest.approx(float(vectors.mean()), abs=1e-4)
    assert float(std) == pytest.approx(float(vectors.std()), rel=1e-5)
    normalized = to_vectors(cache.load("train", "global").frames, 5).double()
    assert float(normalized.mean()) == pytest.approx(0.0, abs=1e-4)
    assert float(normalized.std()) == pytest.approx(1.0, abs=1e-4)
    # a 2-frame model has its own statistics (frames are weighted differently)
    two = to_vectors(cache.load("train", "per_mel_bin", 2).frames, 2).double().reshape(-1, 2, 128)
    assert torch.allclose(two.mean(dim=(0, 1)), torch.zeros(128, dtype=torch.float64), atol=1e-4)
    assert not torch.equal(cache.stats("per_mel_bin", 2)[0], cache.stats("per_mel_bin")[0])
    clip = cache.input_clip(99.9, "global", 2)
    flat = to_vectors(cache.load("train", "global", 2).frames, 2).abs().flatten()
    assert clip["global"] == float(flat.kthvalue(max(1, int(round(0.999 * flat.numel())))).values)
    # the default entry is untouched: per-mel-bin with the cache's frame count
    after = json.loads(cache.stats_path.read_text())
    assert {k: v for k, v in after.items() if k != "variants"} == before
    assert set(after["variants"]) == {"global_frames5", "per_mel_bin_frames2", "global_frames2"}
    assert torch.equal(cache.load("train").frames, per_bin)
    with pytest.raises(ValueError):
        cache.stats("none")
