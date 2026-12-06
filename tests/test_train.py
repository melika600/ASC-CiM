"""Tests for the float training path."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from ascim.data.kws_cache import build_cache
from ascim.models.mlp import build_mlp, count_parameters, fold_batchnorm
from ascim.train.loop import load_train_config, predict, resolve_device, train_float
from ascim.train.metrics import (
    accuracy,
    confusion_matrix,
    layer_statistics,
    per_class_accuracy,
)
from ascim.utils.checkpoint import CheckpointError, file_sha256, load_run_checkpoint
from ascim.utils.config import ConfigError, load_hardware, load_models
from ascim.utils.provenance import REPO_ROOT, create_run_dir, gpu_status
from ascim.utils.seeding import set_seed
from tests.kws_synth import EXCLUDED, make_dataset, synth_config

TRAIN_CONFIG = REPO_ROOT / "configs" / "train" / "kws_fc_float.yaml"
SPEC = load_models(load_hardware())["kws_fc"]


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ascim_data_train")
    make_dataset(path)
    return path


def test_train_config_matches_the_reference() -> None:
    cfg = load_train_config(TRAIN_CONFIG)
    assert (cfg.model, cfg.batchnorm, cfg.batch_size, cfg.epochs) == ("kws_fc", True, 100, 36)
    assert cfg.lr_schedule == ((0, 5e-4), (12, 1e-4), (24, 2e-5))
    assert [cfg.learning_rate(e) for e in (0, 11, 12, 23, 24, 35)] == [
        5e-4, 5e-4, 1e-4, 1e-4, 2e-5, 2e-5]
    assert cfg.checkpoint == "best_val"
    # float epochs live only here: the sweep files have no float stage (they reuse float checkpoints)
    for name in ("kws_fc_full", "kws_fc_scout"):
        sweep = yaml.safe_load((REPO_ROOT / "configs" / "sweeps" / f"{name}.yaml").read_text())
        assert not {"epochs", "float_config", "float_epochs_override"} & set(sweep)
        assert "float_runs" in sweep and "finetune_epochs" in sweep


def test_invalid_train_config(tmp_path: Path) -> None:
    raw = yaml.safe_load(TRAIN_CONFIG.read_text())
    for key, value in (("optimizer", "sgd"), ("checkpoint", "last"), ("epochs", 0),
                       ("lr_schedule", [[3, 1e-3]]), ("lr_schedule", [[0, 1e-3], [0, 1e-4]])):
        path = tmp_path / "bad.yaml"
        path.write_text(yaml.safe_dump({**raw, key: value}))
        with pytest.raises(ConfigError):
            load_train_config(path)
    path.write_text(yaml.safe_dump({**raw, "dropout": 0.5}))
    with pytest.raises(ConfigError, match="expected exactly the keys"):
        load_train_config(path)


def test_model_structure_and_parameter_count() -> None:
    model = build_mlp(SPEC, batchnorm=True)
    assert [type(m).__name__ for m in model] == [
        "Linear", "BatchNorm1d", "ReLU", "Linear", "BatchNorm1d", "ReLU", "Linear"]
    assert not any(isinstance(m, nn.Dropout) for m in model.modules())
    folded = fold_batchnorm(model)
    assert [type(m).__name__ for m in folded] == ["Linear", "ReLU", "Linear", "ReLU", "Linear"]
    assert [(m.in_features, m.out_features) for m in folded if isinstance(m, nn.Linear)] == [
        (490, 128), (128, 128), (128, 12)]
    assert count_parameters(folded) == (80640, 128 + 128 + 12) == (SPEC.weights, 268)
    assert [type(m).__name__ for m in build_mlp(SPEC)] == [type(m).__name__ for m in folded]


def test_fold_batchnorm_matches_the_unfolded_model() -> None:
    torch.manual_seed(0)
    model = build_mlp(SPEC, batchnorm=True)
    model.train()
    for _ in range(5):  # give BatchNorm non-trivial running statistics
        model(torch.randn(64, 490) * 3 + 1)
    for m in model:
        if isinstance(m, nn.BatchNorm1d):
            nn.init.uniform_(m.weight, 0.5, 1.5)
            nn.init.uniform_(m.bias, -0.5, 0.5)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    folded = fold_batchnorm(model)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())  # not modified
    x = torch.randn(200, 490)
    a, b = predict(model, x), predict(folded, x)
    assert float((a - b).abs().max()) <= 1e-4
    assert torch.equal(a.argmax(1), b.argmax(1))
    with pytest.raises(ValueError, match="must directly follow a Linear"):
        fold_batchnorm(nn.Sequential(nn.BatchNorm1d(4)))


def test_metrics() -> None:
    logits = torch.tensor([[2.0, 0, 0], [0, 2.0, 0], [0, 2.0, 0], [0, 0, 2.0]])
    labels = torch.tensor([0, 1, 2, 2])
    assert accuracy(logits, labels) == 0.75
    confusion = confusion_matrix(logits, labels, 3)
    assert confusion.tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    assert per_class_accuracy(confusion) == [1.0, 1.0, 0.5]
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3))
    stats = layer_statistics(model, torch.randn(500, 4))
    assert [s["layer"] for s in stats] == ["L1", "L2"] and [s["n_out"] for s in stats] == [8, 3]
    for s in stats:
        assert s["min"] <= s["mean"] <= s["max"] and s["std"] > 0 and not s["collapsed"]
        assert 0 < s["p99_9_abs"] <= s["max_abs"] == max(abs(s["min"]), abs(s["max"]))
    with torch.no_grad():
        model[0].weight.zero_()
        model[0].bias.fill_(1.0)
    assert layer_statistics(model, torch.randn(50, 4))[0]["collapsed"]  # constant output


def _train(root: Path, seed: int, epochs: int = 3):  # noqa: ANN202
    cfg = load_train_config(TRAIN_CONFIG)
    cache, _ = build_cache(synth_config(), root)
    generator = set_seed(seed)
    model = build_mlp(SPEC, batchnorm=True)
    return train_float(model, cache, cfg, generator, torch.device("cpu"), epochs=epochs)


def test_training_is_deterministic_and_learns(root: Path) -> None:
    first, second, other = _train(root, 0), _train(root, 0), _train(root, 1)
    for a, b in zip(first.model.state_dict().values(), second.model.state_dict().values(),
                    strict=True):
        assert torch.equal(a, b)
    assert first.history == second.history
    assert first.history != other.history
    assert [h["train_part"] for h in first.history] == ["train_aug1", "train_aug2", "train_aug1"]
    assert first.history[-1]["train_loss"] < first.history[0]["train_loss"]
    assert first.best_val_accuracy == max(h["val_accuracy"] for h in first.history)
    assert first.history[first.best_epoch]["val_accuracy"] == first.best_val_accuracy
    assert first.best_val_accuracy > 2 / 12  # the synthetic tones are easy to separate


def test_run_dir_env_extra(tmp_path: Path) -> None:
    status = gpu_status()
    assert status is None or all({"index", "name", "utilization.gpu"} <= set(g) for g in status)
    run_dir = create_run_dir("x", {}, 0, runs_root=tmp_path,
                             env_extra={"device": "cpu", "gpu_status_at_start": status})
    env = json.loads((run_dir / "env.json").read_text())
    assert env["device"] == "cpu" and "gpu_status_at_start" in env and "torch" in env
    assert resolve_device("cpu") == torch.device("cpu")


def test_train_script(root: Path, tmp_path: Path) -> None:
    kws = tmp_path / "kws.yaml"
    raw = yaml.safe_load((REPO_ROOT / "configs" / "kws.yaml").read_text())
    raw["augmentation"]["copies"] = 2
    raw["composition"]["excluded_clips"] = list(EXCLUDED)
    kws.write_text(yaml.safe_dump(raw))
    runs = tmp_path / "runs"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), "--config", str(TRAIN_CONFIG),
         "--kws-config", str(kws), "--seeds", "0", "1", "--epochs", "2", "--tag", "unit",
         "--runs-root", str(runs)],
        check=True, capture_output=True, env={**os.environ, "ASCIM_DATA": str(root)},
    )
    seed_dirs = sorted(runs.glob("*_kws_fc_float_unit_s[01]_*"))
    (summary_dir,) = runs.glob("*_kws_fc_float_unit_summary_*")
    assert len(seed_dirs) == 2
    for run_dir in seed_dirs:
        for name in ("config.yaml", "metrics.json", "summary_curves.csv", "feature_stats.json",
                     "env.json", "plots/curves.png", "checkpoints/best_bn.pt",
                     "checkpoints/folded.pt", "run.log"):
            assert (run_dir / name).is_file(), name
        m = json.loads((run_dir / "metrics.json").read_text())
        assert m["fold_ok"] and m["test_fold_same_predictions"]
        assert m["test_fold_max_logit_diff"] <= 1e-4
        assert m["test_accuracy"] == m["test_accuracy_bn"]
        assert m["parameters"] == {"weights": 80640, "biases": 268, "weights_expected": 80640}
        assert len(m["test_confusion_matrix"]["rows_true_cols_predicted"]) == 12
        assert set(m["test_per_class_accuracy"]) == set(m["test_confusion_matrix"]["labels"])
        assert [s["layer"] for s in m["val_layer_statistics_folded"]] == ["L1", "L2", "L3"]
        assert {"mean", "std", "p99_9_abs", "max_abs"} <= set(m["val_layer_statistics_folded"][0])
        assert m["epochs"] == 2 and "suspect" in m
        env = json.loads((run_dir / "env.json").read_text())
        assert "device" in env and "gpu_status_at_start" in env
        config = yaml.safe_load((run_dir / "config.yaml").read_text())
        assert config["cache_key"] == m["cache_key"] and config["data_seed"] == 0
        loaded = load_run_checkpoint(run_dir)
        assert loaded.sha256 == m["checkpoint_sha256"]["folded.pt"] == file_sha256(loaded.path)
        assert loaded.provenance() == {"path": str(loaded.path), "sha256": loaded.sha256}
        state = loaded.state
        assert sorted(state) == ["0.bias", "0.weight", "2.bias", "2.weight", "4.bias", "4.weight"]
    summary = json.loads((summary_dir / "metrics.json").read_text())
    # a checkpoint that differs from the recorded hash is refused
    with (seed_dirs[0] / "checkpoints" / "folded.pt").open("ab") as f:
        f.write(b"x")
    with pytest.raises(CheckpointError, match="does not match"):
        load_run_checkpoint(seed_dirs[0])
    with pytest.raises(CheckpointError, match="not found"):
        load_run_checkpoint(summary_dir)
    assert summary["seeds"] == [0, 1] and "test_accuracy_std" in summary
    assert (summary_dir / "summary_kws_fc_float_unit.csv").is_file()
