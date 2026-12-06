"""Tests for the anomaly-detection path of the sweep runner."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from ascim.data.ad_cache import build_cache
from ascim.data.logmel import to_vectors
from ascim.hw.effects import HwEffects
from ascim.hw.model import build_hw_mlp
from ascim.models.mlp import build_mlp, fold_batchnorm
from ascim.sweep.checks import AdSuspectRules, flat_loss_flags, load_ad_run_rules, load_run_rules
from ascim.sweep.config import load_sweep_config
from ascim.sweep.runner import SUMMARY_COLUMNS
from ascim.train.ad_loop import clip_scores, keras_defaults, load_ad_train_config, train_autoencoder
from ascim.train.finetune import FinetuneConfig, evaluate_autoencoder_chips, finetune_autoencoder
from ascim.train.metrics import auc_per_machine, layer_statistics
from ascim.utils.config import ConfigError, load_hardware, load_models, load_workloads
from ascim.utils.provenance import REPO_ROOT
from ascim.utils.seeding import set_seed
from tests.ad_synth import SYNTH, make_dataset, synth_config

HW = load_hardware()
MODELS = load_models(HW)
SPEC = MODELS["ae_256s"]
FRAMES = 2                                   # AE-256S: 2 frames x 128 mel bins per vector
TRAIN_CONFIG = REPO_ROOT / "configs" / "train" / "ae_256s_float.yaml"
SWEEPS = REPO_ROOT / "configs" / "sweeps"
FT = FinetuneConfig("adam", 1e-4, 32, "last", "cosine", 1e-6)
CPU = torch.device("cpu")
THREADS = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
SWEEP = {
    "workload": "ad", "model": "ae_256s", "schemes": ["A", "B"], "mode": "one_at_a_time",
    "effects": {"b_out": [4, 8], "sigma": [0.0, 0.1]}, "finetune_epochs": 2,
    "finetune_epoch_fraction": 0.5,
    "finetune": {"optimizer": "adam", "schedule": "cosine", "lr": 1.0e-4, "lr_end": 1.0e-6,
                 "batch_size": 32, "checkpoint": "last"},
}


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ascim_data_ad_sweep")
    make_dataset(path)
    return path


def test_chip_models_have_train_configs_and_workloads() -> None:
    workloads = load_workloads(MODELS)
    for name, frames in (("ae_512", 4), ("ae_256", 2), ("ae_256s", 2)):
        cfg = load_ad_train_config(REPO_ROOT / "configs" / "train" / f"{name}_float.yaml")
        reference = load_ad_train_config(REPO_ROOT / "configs" / "train" / "ae_640_float.yaml")
        assert (cfg.name, cfg.model) == (f"{name}_float", name)
        same = ("optimizer", "learning_rate", "adam_epsilon", "loss", "batch_size", "epochs",
                "bn_momentum", "bn_epsilon", "weight_init", "checkpoint", "max_fpr", "batchnorm")
        assert all(getattr(cfg, k) == getattr(reference, k) for k in same)   # the AE-640 recipe
        assert MODELS[name].layers[0].n_in == frames * 128 == MODELS[name].layers[-1].n_out
        assert workloads[name].passes_per_inference == 1


def test_sweep_config_workload_and_epoch_fraction(tmp_path: Path) -> None:
    raw = {**SWEEP, "seeds": [0], "float_runs": {0: "runs/x"}, "name": "unit"}
    path = tmp_path / "sweep.yaml"

    def load(**changes: object):  # noqa: ANN202
        path.write_text(yaml.safe_dump({**raw, **changes}))
        return load_sweep_config(path, HW)

    cfg = load()
    assert (cfg.workload, cfg.finetune_epoch_fraction, cfg.n_runs) == ("ad", 0.5, 6)
    assert load_sweep_config(SWEEPS / "kws_fc_scout.yaml", HW).workload == "kws"
    for bad in ({"workload": "vision"}, {"finetune_epoch_fraction": 0},
                {"finetune_epoch_fraction": 1.5}, {"finetune_epoch_fraction": True},
                {"workload": "kws"}):                # a fraction is for 'ad' sweeps only
        with pytest.raises(ConfigError):
            load(**bad)


def test_flat_loss_rule(tmp_path: Path) -> None:
    rules = load_ad_run_rules()
    assert rules == AdSuspectRules(0.01, 5)
    assert load_run_rules().max_clip_ratio == 3.0                 # the other section still loads

    def history(*losses: float) -> list[dict]:
        return [{"epoch": i + 1, "train_loss": loss} for i, loss in enumerate(losses)]

    collapsed = history(1.006, 1.0002, 1.0001, 1.0001, 1.0, 1.0, 1.0)   # the Scheme B QAT run
    (flag,) = flat_loss_flags(collapsed, rules)
    assert "flat at the input variance" in flag and "7 consecutive epochs" in flag
    assert flat_loss_flags(history(1.0, 1.0, 1.0, 1.0), rules) == []             # 4 epochs only
    assert flat_loss_flags(history(1.0, 1.0, 0.8, 1.0, 1.0, 1.0, 0.9), rules) == []  # not in a row
    assert flat_loss_flags(history(0.57, 0.52, 0.51, 0.51, 0.50, 0.50), rules) == []
    assert flat_loss_flags(history(1.02, 1.02, 1.02, 1.02, 1.02), rules) == []   # outside 0.01
    assert flat_loss_flags(history(0.995, 1.005, 1.0, 0.992, 1.009), rules) != []
    assert flat_loss_flags(collapsed, rules, normalized=False) == []    # un-normalized inputs
    assert flat_loss_flags([], rules) == []
    raw = yaml.safe_load((REPO_ROOT / "configs" / "run_rules.yaml").read_text())
    path = tmp_path / "rules.yaml"
    for bad in ({"flat_loss_tolerance": 0.0, "flat_loss_min_epochs": 5},
                {"flat_loss_tolerance": 0.01, "flat_loss_min_epochs": 0},
                {"flat_loss_tolerance": 0.01}):
        path.write_text(yaml.safe_dump({**raw, "suspect_ad": bad}))
        with pytest.raises(ConfigError):
            load_ad_run_rules(path)
    path.write_text(yaml.safe_dump({"suspect": raw["suspect"]}))
    with pytest.raises(ConfigError, match="suspect_ad"):
        load_run_rules(path)


@pytest.fixture(scope="module")
def float_model(root: Path):  # noqa: ANN201
    """Folded float AE-256S trained on the synthetic data, with what a hardware model needs."""
    torch.set_num_threads(4)
    cache, _ = build_cache(synth_config(), root)
    raw = {**yaml.safe_load(TRAIN_CONFIG.read_text()), "batch_size": 32}
    path = cache.directory / "train_256s.yaml"
    path.write_text(yaml.safe_dump(raw))
    tcfg = load_ad_train_config(path)
    generator = set_seed(0)
    model = keras_defaults(build_mlp(SPEC, batchnorm=True), tcfg)
    parts = {p: cache.load(p, "global", FRAMES) for p in ("train", "val", "test")}
    train_autoencoder(model, parts["train"].frames, parts["val"].frames, FRAMES, tcfg, generator,
                      CPU, epochs=20)
    folded = fold_batchnorm(model).eval()
    val_vectors = to_vectors(parts["val"].frames, FRAMES)
    clip_init = [s["p99_9_abs"] for s in layer_statistics(folded, val_vectors)]
    return parts, folded, clip_init, cache.input_clip(99.9, "global", FRAMES)


def _hw_model(float_model, effects: HwEffects, scheme: str = "A", seed: int = 0):  # noqa: ANN001, ANN202
    _, folded, clip_init, input_clip = float_model
    generator = set_seed(seed)
    model = build_hw_mlp(SPEC, HW, scheme, effects, state=folded.state_dict(),
                         clip_init=clip_init, input_clip=input_clip)
    return model, generator


def _evaluate(float_model, model) -> dict:  # noqa: ANN001
    parts = float_model[0]
    test, val = parts["test"], parts["val"]
    return evaluate_autoencoder_chips(
        model, test.frames, test.labels.numpy(), test.machine_ids.numpy(), val.frames,
        to_vectors(val.frames, FRAMES), FRAMES, list(HW.hw_effects.eval_noise_seeds()), 0.1)


def test_all_effects_off_equals_the_float_autoencoder(float_model) -> None:  # noqa: ANN001
    parts, folded, _, _ = float_model
    test = parts["test"]
    scores = clip_scores(folded, test.frames, FRAMES, CPU).numpy()
    per_id = auc_per_machine(test.labels.numpy(), scores, test.machine_ids.numpy(), 0.1)
    off = HwEffects(b_out=None, b_in=None, b_w=None, sigma=None)
    for scheme in ("A", "B"):
        model, _ = _hw_model(float_model, off, scheme)
        result = _evaluate(float_model, model)
        assert result["chip_seeds"] == [None]                     # no noise: one evaluation
        assert result["test_auc_per_id"] == [{str(i): r["auc"] for i, r in per_id.items()}]
        assert result["test_accuracy"] == [sum(r["auc"] for r in per_id.values()) / 2]
        assert result["test_pauc"] == [sum(r["pauc"] for r in per_id.values()) / 2]
        assert len(result["val_layers"][0]) == len(SPEC.layers) == 6
    assert result["val_loss"][0] > 0


def test_noisy_evaluation_uses_the_fixed_chips(float_model) -> None:  # noqa: ANN001
    model, _ = _hw_model(float_model, HwEffects.from_defaults(HW, sigma=0.1), "B")
    first, second = _evaluate(float_model, model), _evaluate(float_model, model)
    assert first["chip_seeds"] == list(HW.hw_effects.eval_noise_seeds())
    assert len(first["test_accuracy"]) == len(first["val_loss"]) == len(first["chip_seeds"])
    assert first["test_accuracy"] == second["test_accuracy"]       # fixed chips: reproducible
    assert first["val_loss"] == second["val_loss"] and len(set(first["val_loss"])) > 1
    assert model.training is True                                  # the mode is restored


def _finetune(float_model, fraction: float, seed: int = 0, epochs: int = 3):  # noqa: ANN001, ANN202
    model, generator = _hw_model(float_model, HwEffects.from_defaults(HW, b_w=1), seed=seed)
    windows = float_model[0]["train"].frames.unfold(1, FRAMES, 1)
    history = finetune_autoencoder(model, windows, FT, generator, epochs, fraction)
    return model, history


def test_finetune_autoencoder_subsample_and_schedule(float_model) -> None:  # noqa: ANN001
    n = 27 * 9                                # training clips x vectors per clip (2 frames of 10)
    (first, h1), (second, h2), (_, other) = (
        _finetune(float_model, 0.5), _finetune(float_model, 0.5), _finetune(float_model, 0.5, 1))
    for a, b in zip(first.state_dict().values(), second.state_dict().values(), strict=True):
        assert torch.equal(a, b)                                   # deterministic
    losses = [h["train_loss"] for h in h1]
    assert losses == [h["train_loss"] for h in h2] != [h["train_loss"] for h in other]
    assert [h["epoch"] for h in h1] == [1, 2, 3]
    assert all(h["n_vectors"] == round(0.5 * n) for h in h1)       # half the vectors per epoch
    assert h1[0]["lr"] > h1[1]["lr"] > h1[2]["lr"] == pytest.approx(1e-6)   # cosine over all steps
    _, full = _finetune(float_model, 1.0)
    assert all(h["n_vectors"] == n for h in full)
    assert [h["train_loss"] for h in full] != losses
    with pytest.raises(ValueError, match="epoch_fraction"):
        _finetune(float_model, 0.0)


def test_finetune_autoencoder_draws_a_new_subset_every_epoch(float_model) -> None:  # noqa: ANN001
    windows = float_model[0]["train"].frames.unfold(1, FRAMES, 1)
    n = windows.shape[0] * windows.shape[1]
    generator = set_seed(0)
    expected = [torch.randperm(n, generator=generator)[: round(0.5 * n)] for _ in range(2)]
    assert set(expected[0].tolist()) != set(expected[1].tolist())
    seen: list[torch.Tensor] = []
    model, generator = _hw_model(float_model, HwEffects.from_defaults(HW))
    hook = model.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    finetune_autoencoder(model, windows, FT, generator, 2, 0.5)
    hook.remove()
    vectors = to_vectors(float_model[0]["train"].frames, FRAMES)
    assert torch.equal(torch.cat(seen), torch.cat([vectors[e] for e in expected]))


def test_finetune_recovers_the_loss_at_one_bit_weights(float_model) -> None:  # noqa: ANN001
    model, generator = _hw_model(float_model, HwEffects.from_defaults(HW, b_w=1))
    before = _evaluate(float_model, model)["val_loss"][0]
    windows = float_model[0]["train"].frames.unfold(1, FRAMES, 1)
    finetune_autoencoder(model, windows, FinetuneConfig("adam", 1e-3, 32, "last", "cosine", 1e-6),
                         generator, 10, 1.0)
    assert _evaluate(float_model, model)["val_loss"][0] < before


# ------------------------------ sweep script -------------------------------- #
@pytest.fixture(scope="module")
def float_runs(root: Path, tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """Two AE-256S float runs (global normalization) made by scripts/train_ad.py."""
    work = tmp_path_factory.mktemp("ad_sweep_work")
    ad = work / "ad.yaml"
    raw = yaml.safe_load((REPO_ROOT / "configs" / "ad.yaml").read_text())
    for section, fields in SYNTH.items():
        raw[section].update({k: list(v) if isinstance(v, tuple) else v for k, v in fields.items()})
    ad.write_text(yaml.safe_dump(raw))
    train = work / "train.yaml"
    train.write_text(yaml.safe_dump({**yaml.safe_load(TRAIN_CONFIG.read_text()),
                                     "batch_size": 32, "device": "cpu"}))
    runs = work / "float"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train_ad.py"), "--config", str(train),
         "--ad-config", str(ad), "--seeds", "0", "1", "--epochs", "20", "--normalization",
         "global", "--runs-root", str(runs)],
        check=True, capture_output=True, env={**os.environ, **THREADS, "ASCIM_DATA": str(root)},
    )
    return work, ad, {s: next(runs.glob(f"*_ae_256s_float_s{s}_*")) for s in (0, 1)}


def _sweep(work: Path, ad: Path, root: Path, config: dict, name: str,
           *extra: str) -> subprocess.CompletedProcess:
    path = work / f"{name}.yaml"
    path.write_text(yaml.safe_dump({**config, "name": name}))
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sweep.py"), "--config", str(path),
         "--ad-config", str(ad), "--device", "cpu", "--runs-root", str(work / "runs"), *extra],
        capture_output=True, text=True, env={**os.environ, **THREADS, "ASCIM_DATA": str(root)},
    )


def test_ad_sweep_end_to_end(root: Path, float_runs) -> None:  # noqa: ANN001
    work, ad, runs = float_runs
    config = {**SWEEP, "seeds": [0, 1], "float_runs": {s: str(p) for s, p in runs.items()}}
    done = _sweep(work, ad, root, config, "unit_ad")
    assert done.returncode == 0, done.stderr[-2000:]
    out = work / "runs"
    point_dirs = sorted(out.glob("*_unit_ad_[AB]_*_s[01]_*"))
    assert len(point_dirs) == 2 * 2 * 3                           # seeds x schemes x points
    (summary_dir,) = out.glob("*_unit_ad_summary_*")
    with (summary_dir / "summary_unit_ad.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0])[: len(SUMMARY_COLUMNS)] == SUMMARY_COLUMNS and len(rows) == 6
    assert {"float_test_pauc_mean", "test_pauc_after_mean", "test_pauc_after_std",
            "val_loss_before_mean", "val_loss_after_mean"} <= set(rows[0])
    floats = {s: json.loads((p / "metrics.json").read_text()) for s, p in runs.items()}
    for r in rows:
        assert r["n_seeds"] == "2" and r["val_after_mean"] == ""  # no validation AUC
        assert float(r["float_test"]) == pytest.approx(
            sum(m["test_auc"] for m in floats.values()) / 2)
        assert float(r["drop_vs_float_after_pp"]) == pytest.approx(
            100 * (float(r["float_test"]) - float(r["test_after_mean"])), abs=1e-6)
        assert (r["n_chips"], r["chip_std_after_pp"] != "") == (
            ("5", True) if r["point"] == "sigma0.1" else ("1", False))
    summary = json.loads((summary_dir / "metrics.json").read_text())
    assert summary["metric"] == "auc" and len(summary["raw"]) == 12
    markdown = (summary_dir / "summary_unit_ad.md").read_text()
    assert "AUC" in markdown and "pAUC" in markdown and "accuracy" not in markdown.lower()
    for effect in ("b_out", "sigma"):
        assert (summary_dir / "plots" / f"auc_vs_{effect}.png").is_file()
    assert "Smallest b_out within 1 pp" in (summary_dir / "findings.md").read_text()
    for run_dir in point_dirs:
        for name in ("config.yaml", "metrics.json", "env.json", "run.log", "summary_curves.csv",
                     "checkpoints/hw_finetuned.pt", "seed", "git_commit", "git_dirty"):
            assert (run_dir / name).is_file(), name
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        m = json.loads((run_dir / "metrics.json").read_text())
        seed = cfg["seed"]
        assert cfg["checkpoint"]["path"] == str(runs[seed] / "checkpoints" / "folded.pt")
        assert (cfg["workload_type"], cfg["metric"], cfg["normalization"]) == (
            "ad", "auc", "global")
        assert (cfg["frames_per_vector"], cfg["finetune_epoch_fraction"]) == (2, 0.5)
        assert m["metric"] == "auc" and m["complete"] is True
        assert m["float_test_accuracy"] == floats[seed]["test_auc"]
        assert m["float_test_pauc"] == floats[seed]["test_pauc"]
        assert 0 <= m["test_accuracy_after"] <= 1 and 0 <= m["test_pauc_after"] <= 1
        assert m["val_loss_after"] > 0 and m["float_val_accuracy"] is None
        assert [h["n_vectors"] for h in m["history"]] == [122, 122]   # half of 27 x 9 vectors
        chips = 5 if cfg["effects"]["sigma"] else 1
        after = m["after_finetune"]
        assert len(after["test_pauc"]) == len(after["test_auc_per_id"]) == chips
        assert set(after["test_auc_per_id"][0]) == {"1", "2"}
        assert len(m["clips"]) == 6
        assert [c["start"] for c in m["clips"]] == [
            s["clip"] for s in m["before_finetune"]["val_layers"][0]]
        assert isinstance(m["suspect"], list) and isinstance(m["suspect_before"], list)
        assert cfg["suspect_rules_ad"] == {"flat_loss_tolerance": 0.01, "flat_loss_min_epochs": 5}

    # resume: nothing runs again and the summary is reproduced
    again = _sweep(work, ad, root, config, "unit_ad")
    assert again.returncode == 0, again.stderr[-2000:]
    assert sorted(out.glob("*_unit_ad_[AB]_*_s[01]_*")) == point_dirs
    second = json.loads((sorted(out.glob("*_unit_ad_summary_*"))[-1] / "metrics.json").read_text())
    assert second["n_resumed"] == 12 and second["rows"] == summary["rows"]


def test_ad_sweep_refuses_mismatched_float_runs(root: Path, float_runs) -> None:  # noqa: ANN001
    work, ad, runs = float_runs
    config = {**SWEEP, "seeds": [0], "float_runs": {0: str(runs[0])}}
    wrong_model = _sweep(work, ad, root, {**config, "model": "ae_640"}, "unit_ad_wrong")
    assert wrong_model.returncode != 0
    per_epoch = _sweep(work, ad, root, {**config, "eval_every_epoch": True}, "unit_ad_epochs")
    assert per_epoch.returncode != 0 and "KWS sweeps only" in per_epoch.stderr
    assert not list((work / "runs").glob("*_unit_ad_wrong_*"))
