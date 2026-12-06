"""KWS-TC: host windows and average around the shared per-window chain."""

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

from ascim.hw.effects import HwEffects
from ascim.hw.model import build_hw_mlp, input_clip_tensor
from ascim.models.mlp import build_mlp, count_parameters
from ascim.models.workload import HostOps, HostWrapped, host_wrap
from ascim.train.finetune import calibrate_clips
from ascim.train.loop import load_train_config
from ascim.utils.config import ConfigError, load_hardware, load_models, load_workloads
from ascim.utils.provenance import REPO_ROOT
from tests.kws_synth import EXCLUDED, make_dataset

HW = load_hardware()
MODELS = load_models(HW)
SPEC = MODELS["kws_tc"]
WORKLOADS = load_workloads(MODELS)
TC = WORKLOADS["kws_tc"]
THREADS = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
INPUT_CLIP = {"global": 4.0, "per_coefficient": [3.0, 2.5, 4.0, 3.5, 4.5, 5.0, 4.0, 3.0, 2.0, 6.0]}


def _core(seed: int = 0) -> torch.nn.Sequential:
    torch.manual_seed(seed)
    return build_mlp(SPEC)


# -------------------------------- workloads -------------------------------- #
def test_workloads_file() -> None:
    assert set(WORKLOADS) == {"kws_fc", "kws_tc", "ae_640", "ae_512", "ae_256", "ae_256s"}   # ae_640: the AD reference
    assert (WORKLOADS["kws_fc"].passes_per_inference, TC.passes_per_inference) == (1, 20)
    assert WORKLOADS["kws_fc"].window is None
    window = TC.window
    assert (window["frames"], window["coefficients"], window["window_frames"],
            window["stride_frames"]) == (49, 10, 10, 2)
    assert TC.host_notes()[1] == "average over 20 windows"
    train = load_train_config(REPO_ROOT / "configs" / "train" / "kws_tc_float.yaml")
    reference = load_train_config(REPO_ROOT / "configs" / "train" / "kws_fc_float.yaml")
    assert train.model == "kws_tc"
    assert (train.epochs, train.batch_size, train.lr_schedule, train.batchnorm, train.checkpoint) == (
        reference.epochs, reference.batch_size, reference.lr_schedule, reference.batchnorm,
        reference.checkpoint)                                     # same recipe as KWS-FC


@pytest.mark.parametrize(("change", "message"), [
    (lambda w: w["kws_tc"]["host_ops"][1].update(windows=19), "makes 20 windows"),
    (lambda w: w["kws_tc"].update(passes_per_inference=1), "passes_per_inference"),
    (lambda w: w["kws_tc"]["host_ops"][0].update(coefficients=9), "n_in"),
    (lambda w: w["kws_fc"].update(passes_per_inference=2), "passes_per_inference"),
    (lambda w: w["kws_fc"]["host_ops"][0].update(op="pool"), "op must be one of"),
    (lambda w: w["kws_tc"]["host_ops"].reverse(), "expected"),
    (lambda w: w.update(kws_xx=w["kws_fc"]), "unknown model"),
])
def test_invalid_workloads(tmp_path: Path, change, message: str) -> None:  # noqa: ANN001
    raw = yaml.safe_load((REPO_ROOT / "configs" / "workloads.yaml").read_text())
    change(raw["workloads"])
    path = tmp_path / "workloads.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match=message):
        load_workloads(MODELS, path)


# ------------------------------- host steps ------------------------------- #
def test_windows_are_frames_2k_to_2k_plus_9() -> None:
    host = HostOps(TC)
    frames = torch.arange(49.0)[None, :, None] * 100 + torch.arange(10.0)[None, None, :]
    x = torch.cat([frames, frames + 10000]).reshape(2, 490)       # value = clip, frame, coefficient
    windows = host.before(x)
    assert windows.shape == (40, 100) and host.passes == 20
    for clip in range(2):
        for k in range(20):
            expected = (frames[0, 2 * k: 2 * k + 10] + 10000 * clip).reshape(100)
            assert torch.equal(windows[clip * 20 + k], expected)  # index = frame·10 + j
    assert float(windows.max()) == 10000 + 4709                    # frame 48 is not used
    y = torch.randn(40, 12)
    assert torch.allclose(host.after(y), torch.stack([y[:20].mean(0), y[20:].mean(0)]))
    with pytest.raises(ValueError, match="490 features"):
        host.before(torch.zeros(2, 100))
    flat = HostOps(WORKLOADS["kws_fc"])                           # no window: nothing to do
    assert flat.before(x) is x and flat.after(y) is y and host_wrap(_core(), None).__class__ is torch.nn.Sequential


def test_float_model_is_the_per_window_chain_averaged() -> None:
    core = _core()
    model = host_wrap(core, TC)
    assert isinstance(model, HostWrapped) and count_parameters(core)[0] == SPEC.weights == 15360
    assert list(model.state_dict()) == [f"core.{k}" for k in core.state_dict()]
    x = torch.randn(3, 490)
    with torch.no_grad():
        per_window = torch.stack([core(x.reshape(3, 49, 10)[:, 2 * k: 2 * k + 10].reshape(3, 100))
                                  for k in range(20)], dim=1)
        assert torch.allclose(model(x), per_window.mean(dim=1), atol=1e-6)


@pytest.mark.parametrize("scheme", ["A", "B"])
def test_all_effects_off_equals_the_float_model_exactly(scheme: str) -> None:
    core = _core().eval()
    reference = host_wrap(core, TC)
    model = build_hw_mlp(SPEC, HW, scheme, HwEffects(), state=core.state_dict(), workload=TC)
    x = torch.randn(16, 490)
    with torch.no_grad():
        for mode in (model.train(), model.eval()):
            assert torch.equal(mode(x), reference(x))             # bit-identical


# ------------------------------ hardware model ------------------------------ #
def _per_window_outputs(model, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN001
    """Model output and the final layer's per-pass output of one forward pass."""
    seen = []
    handle = model.layers[-1].register_forward_hook(lambda m, i, o: seen.append(o.detach()))
    with torch.no_grad():
        out = model(x)
    handle.remove()
    assert len(seen) == 1                                         # all windows in one pass
    return out, seen[0]


@pytest.mark.parametrize("scheme", ["A", "B"])
def test_all_windows_see_the_same_weight_perturbation(scheme: str) -> None:
    """One noise instance per forward pass, shared by the 20 windows (same programmed cells).

    A clip that is constant over the frames gives 20 identical windows: their
    outputs are equal exactly if the weight perturbations are equal.
    """
    effects = HwEffects.from_defaults(HW, sigma=0.1, b_out=None, b_in=None)
    model = build_hw_mlp(SPEC, HW, scheme, effects, state=_core().state_dict(), workload=TC)
    x = torch.randn(4, 1, 10).expand(4, 49, 10).reshape(4, 490)
    model.eval()
    model.set_chip(3)                                             # fixed seed
    out, passes = _per_window_outputs(model, x)
    passes = passes.reshape(4, 20, 12)
    # equal up to float rounding of the batched product (the noise changes outputs by > 1e-3)
    assert torch.allclose(passes, passes[:, :1].expand(4, 20, 12), rtol=0, atol=1e-6)
    assert torch.allclose(out, passes[:, 0], atol=1e-6)           # mean of identical windows
    again, _ = _per_window_outputs(model, x)
    assert torch.equal(out, again)                                # the chip is fixed
    model.set_chip(4)
    other, _ = _per_window_outputs(model, x)
    assert float((out - other).abs().max()) > 1e-3
    clean = build_hw_mlp(SPEC, HW, scheme, HwEffects.from_defaults(HW, sigma=None, b_out=None,
                                                                   b_in=None),
                         state=_core().state_dict(), workload=TC).eval()
    assert float((out - _per_window_outputs(clean, x)[0]).abs().max()) > 1e-3   # the noise is there
    # training: resampled on every forward pass, still one instance for all windows
    model.train()
    torch.manual_seed(0)
    first, passes = _per_window_outputs(model, x)
    passes = passes.reshape(4, 20, 12)
    # equal up to float rounding of the batched product (the noise changes outputs by > 1e-3)
    assert torch.allclose(passes, passes[:, :1].expand(4, 20, 12), rtol=0, atol=1e-6)
    second, _ = _per_window_outputs(model, x)
    assert float((first - second).abs().max()) > 1e-3


def test_clip_statistics_cover_all_windows_of_the_batch() -> None:
    model = build_hw_mlp(SPEC, HW, "A", HwEffects.from_defaults(HW), state=_core().state_dict(),
                         input_clip=INPUT_CLIP, workload=TC)
    shapes = []
    handles = [layer.out_quant.register_forward_hook(
        lambda m, i, o: shapes.append(tuple(i[0].shape))) for layer in model.layers]
    x = torch.randn(7, 490)
    model.train()
    out = model(x)
    assert out.shape == (7, 12)
    assert shapes == [(140, 64), (140, 64), (140, 64), (140, 12)]  # one call per layer, 7 × 20 rows
    for handle in handles:
        handle.remove()
    # per-window outputs are quantized (255 levels), then averaged at the host
    model.eval()
    _, passes = _per_window_outputs(model, x)
    step = float(model.layers[-1].out_quant.clip) / 127
    assert torch.allclose(passes / step, torch.round(passes / step), atol=1e-4)
    clips = calibrate_clips(model, torch.randn(50, 490), 10, 3, torch.Generator().manual_seed(0))
    assert len(clips) == 4 and all(c > 0 for c in clips)


@pytest.mark.parametrize("mode", ["global", "per_coefficient"])
@pytest.mark.parametrize("scheme", ["A", "B"])
def test_input_clip_folds_into_the_shared_first_layer(mode: str, scheme: str) -> None:
    """Every window has the same 10-coefficient pattern, so c_j folds into the shared rows."""
    core = _core().double()
    reference = host_wrap(core, TC)
    effects = HwEffects(b_in=5, input_clip_mode=mode)
    model = build_hw_mlp(SPEC, HW, scheme, effects, state=core.state_dict(),
                         input_clip=INPUT_CLIP, workload=TC).double().eval()
    x = torch.randn(8, 490, dtype=torch.float64) * 3
    clip = input_clip_tensor(INPUT_CLIP, mode, 490).double()      # per feature of the clip
    step = clip / 15                                              # 31 levels
    x_hat = torch.clamp(torch.round(x / step), -15, 15) * step    # quantized in feature units
    assert float((model(x) - reference(x_hat)).abs().max()) <= 1e-10
    first = model.layers[0]
    window_clip = input_clip_tensor(INPUT_CLIP, mode, 100).double()
    assert torch.allclose(first.input_scale, window_clip.expand(100))
    assert torch.equal(first.effective_weight(), first.weight * window_clip)
    if mode == "per_coefficient":                                 # 10 values, repeated per frame
        assert torch.equal(window_clip.reshape(10, 10), window_clip[:10].expand(10, 10))


# ------------------------------- end to end ------------------------------- #
@pytest.fixture(scope="module")
def tc_runs(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    """Synthetic data and one KWS-TC float run made by scripts/train.py."""
    root = tmp_path_factory.mktemp("ascim_data_tc")
    make_dataset(root)
    work = tmp_path_factory.mktemp("tc_work")
    kws = work / "kws.yaml"
    raw = yaml.safe_load((REPO_ROOT / "configs" / "kws.yaml").read_text())
    raw["augmentation"]["copies"] = 2
    raw["composition"]["excluded_clips"] = list(EXCLUDED)
    kws.write_text(yaml.safe_dump(raw))
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "train.py"), "--config",
         str(REPO_ROOT / "configs" / "train" / "kws_tc_float.yaml"), "--kws-config", str(kws),
         "--seeds", "0", "--epochs", "3", "--runs-root", str(work / "float_runs")],
        capture_output=True, text=True, env={**os.environ, **THREADS, "ASCIM_DATA": str(root)},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return root, work, kws, next((work / "float_runs").glob("*_kws_tc_float_s0_*"))


def test_float_run_saves_the_chip_chain(tc_runs) -> None:  # noqa: ANN001
    _, _, _, run = tc_runs
    metrics = json.loads((run / "metrics.json").read_text())
    config = yaml.safe_load((run / "config.yaml").read_text())
    assert metrics["parameters"]["weights"] == 15360 and metrics["fold_ok"]
    assert config["workload"]["passes_per_inference"] == 20
    state = torch.load(run / "checkpoints" / "folded.pt", map_location="cpu")
    assert [tuple(v.shape) for k, v in state.items() if k.endswith("weight")] == [
        (64, 100), (64, 64), (64, 64), (12, 64)]                  # no "core." prefix, no host step
    assert len(metrics["val_layer_statistics_folded"]) == 4


def test_scout_sweep_end_to_end(tc_runs) -> None:  # noqa: ANN001
    root, work, kws, run = tc_runs
    config = {
        "model": "kws_tc", "schemes": ["A", "B"], "mode": "one_at_a_time",
        "effects": {"b_out": [4, 8], "sigma": [0.0, 0.1]}, "seeds": [0],
        "float_runs": {0: str(run)}, "finetune_epochs": 1, "name": "unit_tc",
        "finetune": {"optimizer": "adam", "schedule": "cosine", "lr": 1e-4, "lr_end": 1e-6,
                     "batch_size": 100, "checkpoint": "last"},
    }
    path = work / "unit_tc.yaml"
    path.write_text(yaml.safe_dump(config))
    done = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "sweep.py"), "--config", str(path),
         "--kws-config", str(kws), "--device", "cpu", "--runs-root", str(work / "runs")],
        capture_output=True, text=True, env={**os.environ, **THREADS, "ASCIM_DATA": str(root)},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    (summary_dir,) = (work / "runs").glob("*_unit_tc_summary_*")
    with (summary_dir / "summary_unit_tc.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and all(0 < float(r["test_after_mean"]) <= 1 for r in rows)
    assert (summary_dir / "findings.md").is_file()
    point = next((work / "runs").glob("*_unit_tc_A_sigma0.1_s0_*"))
    config_out = yaml.safe_load((point / "config.yaml").read_text())
    metrics = json.loads((point / "metrics.json").read_text())
    assert config_out["workload"]["passes_per_inference"] == 20
    assert len(metrics["clips"]) == 4 and len(metrics["after_finetune"]["test_accuracy"]) == 5
    # the float accuracy the sweep compares with is the windowed float model's
    float_metrics = json.loads((run / "metrics.json").read_text())
    assert float(rows[0]["float_test"]) == pytest.approx(float_metrics["test_accuracy"])
