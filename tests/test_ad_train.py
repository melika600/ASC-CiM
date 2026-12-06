"""Tests for the autoencoder float training path and the AUC metrics."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from ascim.data.ad_cache import build_cache
from ascim.data.logmel import to_vectors
from ascim.models.mlp import build_mlp, count_parameters, fold_batchnorm
from ascim.train.ad_loop import (
    clip_scores,
    gather_vectors,
    keras_defaults,
    load_ad_train_config,
    train_autoencoder,
    vector_errors,
)
from ascim.train.metrics import auc_per_machine, roc_auc
from ascim.utils.config import ConfigError, load_hardware, load_models
from ascim.utils.provenance import REPO_ROOT
from ascim.utils.seeding import set_seed
from tests.ad_synth import SYNTH, make_dataset, synth_config

TRAIN_CONFIG = REPO_ROOT / "configs" / "train" / "ae_640_float.yaml"
SPEC = load_models(load_hardware())["ae_640"]


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ascim_data_ad_train")
    make_dataset(path)
    return path


def test_train_config_matches_the_reference() -> None:
    cfg = load_ad_train_config(TRAIN_CONFIG)
    assert (cfg.optimizer, cfg.loss, cfg.epochs, cfg.batch_size, cfg.shuffle) == (
        "adam", "mean_squared_error", 100, 512, True)          # baseline.yaml fit.*
    assert (cfg.learning_rate, cfg.adam_epsilon) == (1e-3, 1e-7)   # Keras Adam defaults
    assert (cfg.bn_momentum, cfg.bn_epsilon, cfg.weight_init) == (0.99, 1e-3, "glorot_uniform")
    assert cfg.checkpoint == "last_epoch" and cfg.max_fpr == 0.1 and cfg.batchnorm is True


def test_invalid_train_config(tmp_path: Path) -> None:
    raw = yaml.safe_load(TRAIN_CONFIG.read_text())
    for change in ({"optimizer": "sgd"}, {"loss": "mae"}, {"checkpoint": "best_val"},
                   {"epochs": 0}, {"max_fpr": 0.0}, {"data_device": "disk"},
                   {"weight_init": "he"}, {"bn_momentum": 1.0}):
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump({**raw, **change}))
        with pytest.raises(ConfigError):
            load_ad_train_config(path)
    path.write_text(yaml.safe_dump({k: v for k, v in raw.items() if k != "loss"}))
    with pytest.raises(ConfigError, match="expected exactly the keys"):
        load_ad_train_config(path)


def test_model_is_the_reference_autoencoder() -> None:
    cfg = load_ad_train_config(TRAIN_CONFIG)
    set_seed(0)
    model = keras_defaults(build_mlp(SPEC, batchnorm=True), cfg)
    linears = [m for m in model if isinstance(m, nn.Linear)]
    norms = [m for m in model if isinstance(m, nn.BatchNorm1d)]
    assert [(m.in_features, m.out_features) for m in linears] == [
        (640, 128), (128, 128), (128, 128), (128, 128), (128, 8),
        (8, 128), (128, 128), (128, 128), (128, 128), (128, 640)]
    assert len(norms) == 9 and isinstance(model[-1], nn.Linear)   # BatchNorm on every hidden layer
    assert all(m.momentum == pytest.approx(0.01) and m.eps == 1e-3 for m in norms)
    assert all(float(m.bias.detach().abs().max()) == 0.0 for m in linears)
    bound = (6 / (640 + 128)) ** 0.5                              # Glorot uniform limit
    assert bound * 0.95 < float(linears[0].weight.detach().abs().max()) <= bound
    assert count_parameters(model)[0] == SPEC.weights == 264192


def test_roc_auc_matches_sklearn() -> None:
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for trial in range(60):
        n = int(rng.integers(5, 300))
        labels = rng.integers(0, 2, n)
        if labels.min() == labels.max():
            continue
        scores = rng.normal(size=n) + labels * rng.uniform(0, 2)
        if trial % 3 == 0:
            scores = np.round(scores, 1)          # tied scores
        for max_fpr in (None, 0.1, 0.03, 0.5):
            assert roc_auc(labels, scores, max_fpr) == pytest.approx(
                sklearn_metrics.roc_auc_score(labels, scores, max_fpr=max_fpr), abs=1e-12)


def test_roc_auc_known_values() -> None:
    labels = np.array([0, 0, 0, 1, 1])
    assert roc_auc(labels, np.array([1.0, 2.0, 3.0, 4.0, 5.0])) == 1.0
    assert roc_auc(labels, np.array([5.0, 4.0, 3.0, 2.0, 1.0])) == 0.0
    assert roc_auc(labels, np.zeros(5)) == 0.5                    # all tied
    assert roc_auc(labels, np.array([1.0, 2.0, 3.0, 4.0, 5.0]), max_fpr=0.1) == 1.0
    assert roc_auc(labels, np.zeros(5), max_fpr=0.1) == pytest.approx(0.5)   # chance
    with pytest.raises(ValueError, match="both normal and anomalous"):
        roc_auc(np.zeros(4), np.arange(4.0))
    with pytest.raises(ValueError, match="max_fpr"):
        roc_auc(labels, np.arange(5.0), max_fpr=0.0)
    per_id = auc_per_machine(np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.8, 0.2]),
                             np.array([1, 1, 2, 2]), 0.1)
    assert per_id[1]["auc"] == 1.0 and per_id[2]["auc"] == 0.0
    assert per_id[1]["n_normal"] == 1 and per_id[2]["n_anomaly"] == 1


def test_gather_vectors_and_scores() -> None:
    frames = torch.randn(4, 9, 6)
    windows = frames.unfold(1, 5, 1)
    every = gather_vectors(windows, torch.arange(4 * 5))
    assert torch.equal(every, to_vectors(frames, 5))
    index = torch.tensor([7, 0, 19])
    assert torch.equal(gather_vectors(windows, index), every[index])

    model = nn.Linear(30, 30)
    errors = vector_errors(model, frames, 5, torch.device("cpu"))
    x = to_vectors(frames, 5)
    expected = ((x - model(x)) ** 2).mean(dim=1).reshape(4, 5).double()
    assert errors.shape == (4, 5) and torch.allclose(errors, expected, atol=1e-7)
    # 01_test.py: y_pred = mean over the clip's vectors of mean(square(data - pred), axis=1)
    assert torch.allclose(clip_scores(model, frames, 5, torch.device("cpu")), expected.mean(dim=1))


def _train(root: Path, seed: int, epochs: int = 3, **changes: object):
    cfg = synth_config()
    cache, _ = build_cache(cfg, root)
    raw = {**yaml.safe_load(TRAIN_CONFIG.read_text()), "batch_size": 32, **changes}
    path = cache.directory / "train.yaml"
    path.write_text(yaml.safe_dump(raw))
    tcfg = load_ad_train_config(path)
    generator = set_seed(seed)
    model = keras_defaults(build_mlp(SPEC, batchnorm=True), tcfg)
    train, val = cache.load("train"), cache.load("val")
    history = train_autoencoder(model, train.frames, val.frames, 5, tcfg, generator,
                                torch.device("cpu"), epochs=epochs)
    return model, history, cache


def _losses(history: list[dict]) -> list[tuple[float, float]]:
    return [(h["train_loss"], h["val_loss"]) for h in history]


def test_training_is_deterministic_and_learns(root: Path) -> None:
    (first, h1, cache), (second, h2, _), (_, h3, _) = (
        _train(root, 0), _train(root, 0), _train(root, 1))
    for a, b in zip(first.state_dict().values(), second.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    assert _losses(h1) == _losses(h2) and _losses(h1) != _losses(h3)
    assert [h["epoch"] for h in h1] == [0, 1, 2] and all(h["seconds"] > 0 for h in h1)
    assert h1[-1]["train_loss"] < h1[0]["train_loss"]
    # features kept in host memory give the same result
    on_cpu, h4, _ = _train(root, 0, data_device="cpu")
    assert _losses(h4) == _losses(h1)

    # folding BatchNorm does not change the anomaly scores
    test = cache.load("test")
    cpu = torch.device("cpu")
    scores = clip_scores(first, test.frames, 5, cpu)
    folded = clip_scores(fold_batchnorm(first), test.frames, 5, cpu)
    assert torch.allclose(scores, folded, rtol=1e-4)


def test_autoencoder_separates_the_synthetic_anomalies(root: Path) -> None:
    model, _, cache = _train(root, 0, epochs=30)
    test = cache.load("test")
    scores = clip_scores(model, test.frames, 5, torch.device("cpu")).numpy()
    per_id = auc_per_machine(test.labels.numpy(), scores, test.machine_ids.numpy(), 0.1)
    assert set(per_id) == {1, 2} and all(row["auc"] > 0.9 for row in per_id.values())


def test_train_ad_script(root: Path, tmp_path: Path) -> None:
    ad = tmp_path / "ad.yaml"
    raw = yaml.safe_load((REPO_ROOT / "configs" / "ad.yaml").read_text())
    for section, fields in SYNTH.items():
        raw[section].update({k: list(v) if isinstance(v, tuple) else v for k, v in fields.items()})
    ad.write_text(yaml.safe_dump(raw))
    train = tmp_path / "train.yaml"
    train.write_text(yaml.safe_dump({**yaml.safe_load(TRAIN_CONFIG.read_text()),
                                     "batch_size": 32, "device": "cpu"}))
    runs = tmp_path / "runs"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train_ad.py"), "--config", str(train),
         "--ad-config", str(ad), "--seeds", "0", "1", "--epochs", "2", "--tag", "unit",
         "--runs-root", str(runs)],
        check=True, capture_output=True, env={**os.environ, "ASCIM_DATA": str(root)},
    )
    seed_dirs = sorted(runs.glob("*_ae_640_float_unit_s[01]_*"))
    (summary_dir,) = runs.glob("*_ae_640_float_unit_summary_*")
    assert len(seed_dirs) == 2
    for run_dir in seed_dirs:
        for name in ("config.yaml", "metrics.json", "summary_curves.csv", "summary_per_id.csv",
                     "summary_anomaly_scores.csv", "feature_stats.json", "env.json", "seed",
                     "git_commit", "git_dirty", "plots/curves.png", "checkpoints/last_bn.pt",
                     "checkpoints/folded.pt", "run.log"):
            assert (run_dir / name).is_file(), name
        m = json.loads((run_dir / "metrics.json").read_text())
        assert m["fold_ok"] and m["epochs"] == 2 and m["normalization"] == "per_mel_bin"
        assert m["parameters"] == {"weights": 264192, "biases": 1672, "weights_expected": 264192}
        assert set(m["test_per_id"]) == {"1", "2"}
        assert m["test_auc"] == pytest.approx(
            sum(r["auc"] for r in m["test_per_id"].values()) / 2)
        assert {"auc", "pauc", "n_normal", "n_anomaly"} == set(m["test_per_id"]["1"])
        assert [s["layer"] for s in m["val_layer_statistics_folded"]] == [
            f"L{i}" for i in range(1, 11)]
        assert m["reference_check"]["target"] == 0.85 and "suspect" in m
        assert set(m["checkpoint_sha256"]) == {"last_bn.pt", "folded.pt"}
        with (run_dir / "summary_anomaly_scores.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 22 and set(rows[0]) == {"clip", "machine_id", "label", "score"}
        config = yaml.safe_load((run_dir / "config.yaml").read_text())
        assert config["task"] == "train_float_ad" and config["cache_key"] == m["cache_key"]
    summary = json.loads((summary_dir / "metrics.json").read_text())
    assert summary["seeds"] == [0, 1] and "test_auc_std" in summary and "auc_id_01_mean" in summary
    assert summary["reference_check"]["auc"] == summary["test_auc_mean"]
    assert (summary_dir / "summary_ae_640_float_unit.csv").is_file()

    # final-layer clipping check on one of the runs (standalone path, no fine-tuning)
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "ad_clip_check.py"), "--float-run",
         str(seed_dirs[0]), "--device", "cpu", "--runs-root", str(runs)],
        check=True, capture_output=True, env={**os.environ, "ASCIM_DATA": str(root)},
    )
    (check_dir,) = runs.glob("*_ad_clip_check_*")
    check = json.loads((check_dir / "metrics.json").read_text())
    first = json.loads((seed_dirs[0] / "metrics.json").read_text())
    assert check["float"]["auc"] == pytest.approx(first["test_auc"], abs=1e-9)
    assert len(check["rows"]) == 2 * 3 * 2       # conversions × final-layer settings × schemes
    off = [r for r in check["rows"] if r["final_quantizer"] == "off"]
    assert all(r["final_clip"] is None for r in off)
    assert all(r["final_clip"] > 0 for r in check["rows"] if r["final_quantizer"] != "off")
    assert (check_dir / "summary_clip_check.csv").is_file()
    assert (check_dir / "summary_clip_check.md").is_file()
