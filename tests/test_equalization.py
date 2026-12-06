"""Tests for the cross-layer equalization of folded checkpoints."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from ascim.hw.effects import HwEffects
from ascim.hw.equalization import equalize_cross_layer, weight_spread
from ascim.hw.model import build_hw_mlp
from ascim.models.mlp import build_mlp, fold_batchnorm
from ascim.sweep.config import load_sweep_config
from ascim.utils.config import ConfigError, load_hardware, load_models
from ascim.utils.provenance import REPO_ROOT

HW = load_hardware()
MODELS = load_models(HW)
# real folded checkpoints (git-ignored); the tests on them are skipped where they are missing
AE_256S = REPO_ROOT / "runs/20261203-022856_ae_256s_float_s0_2c88/checkpoints/folded.pt"
KWS_TC = REPO_ROOT / "runs/20261123-052037_kws_tc_float_s0_3e4e/checkpoints/folded.pt"


def _sequential(state: dict[str, torch.Tensor], relu: list[bool]) -> nn.Sequential:
    """Float64 dense chain of a folded state dict (ReLU after the layers flagged in ``relu``)."""
    modules: list[nn.Module] = []
    indices = sorted({int(k.split(".")[0]) for k in state})
    for i, act in zip(indices, relu, strict=True):
        w = state[f"{i}.weight"]
        layer = nn.Linear(w.shape[1], w.shape[0]).double()
        with torch.no_grad():
            layer.weight.copy_(w)
            layer.bias.copy_(state[f"{i}.bias"])
        modules.append(layer)
        if act:
            modules.append(nn.ReLU())
    return nn.Sequential(*modules)


def _folded_with_spread(name: str, seed: int = 0, spread: float = 2.0) -> tuple[dict[str, torch.Tensor], list[bool]]:
    """A folded model whose BatchNorm scales differ by orders of magnitude between neurons."""
    spec = MODELS[name]
    generator = torch.Generator().manual_seed(seed)
    model = build_mlp(spec, batchnorm=True)
    for module in model:
        if isinstance(module, nn.BatchNorm1d):
            n = module.num_features
            with torch.no_grad():
                module.weight.copy_(torch.exp(spread * torch.randn(n, generator=generator))
                                    * torch.where(torch.rand(n, generator=generator) < 0.3,
                                                  -1.0, 1.0))        # also negative γ
                module.running_var.copy_(torch.exp(spread * torch.randn(n, generator=generator)))
                module.running_mean.copy_(torch.randn(n, generator=generator))
                module.bias.copy_(torch.randn(n, generator=generator))
    relu = [layer.act == "relu" for layer in spec.layers]
    return fold_batchnorm(model.eval()).state_dict(), relu


def _relative_difference(state, new, relu, n_in: int) -> float:  # noqa: ANN001
    x = torch.randn(512, n_in, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        before, after = _sequential(state, relu)(x), _sequential(new, relu)(x)
    return float((after - before).abs().max() / before.abs().max())


@pytest.mark.parametrize("name", ["ae_256s", "kws_fc"])
def test_equalization_keeps_the_float_function_and_evens_the_ranges(name: str) -> None:
    state, relu = _folded_with_spread(name)
    new, report = equalize_cross_layer(state, relu, max_sweeps=500, tolerance=1e-4)
    assert _relative_difference(state, new, relu, MODELS[name].layers[0].n_in) < 1e-5
    assert report["converged"] and 1 <= report["sweeps"] < 500 and report["dead_neurons"] == 0
    assert report["max_scale_change"] <= 1e-4
    assert report["pairs"] == [[l, l + 1] for l in range(len(relu) - 1)]
    assert report["before"] == weight_spread(state) and report["after"] == weight_spread(new)
    # after convergence a hidden neuron's row range equals the range of its fan-out column
    indices = sorted({int(k.split(".")[0]) for k in new})
    for a, b in zip(indices[:-1], indices[1:], strict=True):
        rows = new[f"{a}.weight"].abs().amax(dim=1)
        columns = new[f"{b}.weight"].abs().amax(dim=0)
        assert torch.allclose(rows, columns, rtol=1e-3)
    for before, after in zip(report["before"][:-1], report["after"][:-1], strict=True):
        assert after["row_spread"] < before["row_spread"]
    assert all(v["min"] > 0 for v in report["scale"].values())       # positive scales
    for key, value in state.items():                                 # the input is not modified
        assert new[key].dtype == value.dtype and new[key] is not value


def test_equalization_details() -> None:
    state = {"0.weight": torch.tensor([[4.0, -2.0], [0.5, 0.25], [0.0, 0.0]]),
             "0.bias": torch.tensor([1.0, -1.0, 3.0]),
             "1.weight": torch.tensor([[1.0, -8.0, 2.0], [-0.25, 2.0, 0.0]]),
             "1.bias": torch.tensor([0.5, 0.5])}
    new, report = equalize_cross_layer(state, [True, False])
    # neuron 0: r = 4 and 1 -> s = 2; neuron 1: r = 0.5 and 8 -> s = 0.25; neuron 2 is dead
    assert torch.allclose(new["0.weight"], torch.tensor([[2.0, -1.0], [2.0, 1.0], [0.0, 0.0]]))
    assert torch.allclose(new["0.bias"], torch.tensor([0.5, -4.0, 3.0]))
    assert torch.allclose(new["1.weight"], torch.tensor([[2.0, -2.0, 2.0], [-0.5, 0.5, 0.0]]))
    assert torch.equal(new["1.bias"], state["1.bias"])
    assert report["dead_neurons"] == 1 and report["converged"] and report["sweeps"] == 2
    assert report["scale"] == {"0": {"min": 0.25, "max": 2.0}}
    # without a ReLU between the layers the pair is not equalized
    same, none = equalize_cross_layer(state, [False, False])
    assert none["pairs"] == [] and none["sweeps"] == 0
    assert all(torch.equal(same[k], state[k]) for k in state)
    with pytest.raises(ValueError, match="relu has"):
        equalize_cross_layer(state, [True])
    capped, report = equalize_cross_layer(_folded_with_spread("ae_256s")[0],
                                          [True] * 5 + [False], max_sweeps=1)
    assert report["sweeps"] == 1 and not report["converged"]


@pytest.mark.parametrize(("path", "name"), [(AE_256S, "ae_256s"), (KWS_TC, "kws_tc")])
def test_equalization_of_the_stored_checkpoints(path: Path, name: str) -> None:
    if not path.is_file():
        pytest.skip(f"{path} is not on this machine")
    state = torch.load(path, map_location="cpu", weights_only=True)
    relu = [layer.act == "relu" for layer in MODELS[name].layers]
    new, report = equalize_cross_layer(state, relu)
    assert _relative_difference(state, new, relu, MODELS[name].layers[0].n_in) < 1e-5
    assert report["sweeps"] <= 20 and report["max_scale_change"] < 0.01
    assert (max(s["max_over_std"] for s in report["after"])
            < max(s["max_over_std"] for s in report["before"]))


def test_option_defaults_to_none_and_keeps_old_configs(tmp_path: Path) -> None:
    assert HW.hw_effects.weight_equalization == "none"
    effects = HwEffects.from_defaults(HW)
    assert effects.weight_equalization == "none"
    assert "weight_equalization" not in effects.to_dict()            # run configs unchanged
    assert "weight_equalization" not in HW.hw_effects.to_dict()
    assert {k: v for k, v in dataclasses.asdict(effects).items()
            if k != "weight_equalization"} == effects.to_dict()
    on = dataclasses.replace(effects, weight_equalization="cle")
    assert on.to_dict()["weight_equalization"] == "cle"
    with pytest.raises(ValueError, match="weight_equalization"):
        HwEffects(weight_equalization="dfq")
    raw = yaml.safe_load((REPO_ROOT / "configs" / "hardware.yaml").read_text())
    raw["hw_effects"]["weight_equalization"] = "dfq"
    path = tmp_path / "hardware.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="weight_equalization"):
        load_hardware(path)


def test_hardware_model_applies_the_equalization() -> None:
    spec = MODELS["ae_256s"]
    state, relu = _folded_with_spread("ae_256s")
    x = torch.randn(64, spec.layers[0].n_in, generator=torch.Generator().manual_seed(2))
    off = HwEffects()
    for scheme in ("A", "B"):
        plain = build_hw_mlp(spec, HW, scheme, off, state=state).eval()
        equalized = build_hw_mlp(spec, HW, scheme,
                                 dataclasses.replace(off, weight_equalization="cle"),
                                 state=state).eval()
        assert plain.equalization is None and equalized.equalization["sweeps"] >= 1
        expected, _ = equalize_cross_layer(state, relu)
        assert torch.equal(equalized.layers[0].weight, expected["0.weight"])
        assert torch.equal(plain.layers[0].weight, state["0.weight"])
        with torch.no_grad():
            a, b = plain(x), equalized(x)
        assert float((a - b).abs().max() / a.abs().max()) < 1e-4     # float32 forward pass


def test_sweep_file_option(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "sweeps" / "kws_fc_scout.yaml").read_text())
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(raw))
    cfg = load_sweep_config(path, HW)
    assert cfg.weight_equalization is None
    assert all(cfg.effects(p, HW) == p.effects(HW) for p in cfg.points)
    path.write_text(yaml.safe_dump({**raw, "weight_equalization": "cle"}))
    cfg = load_sweep_config(path, HW)
    assert all(cfg.effects(p, HW).weight_equalization == "cle" for p in cfg.points)
    assert [p.label for p in cfg.points][0] == "default"             # labels are unchanged
    path.write_text(yaml.safe_dump({**raw, "weight_equalization": "dfq"}))
    with pytest.raises(ConfigError, match="weight_equalization"):
        load_sweep_config(path, HW)
