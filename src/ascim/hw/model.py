"""Hardware-aware fully connected model built from a folded float checkpoint."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from ascim.hw.crossbar import CrossbarLinear
from ascim.hw.effects import HwEffects
from ascim.hw.equalization import equalize_cross_layer
from ascim.hw.quant import InputQuantizer
from ascim.utils.checkpoint import LoadedCheckpoint, load_run_checkpoint
from ascim.models.workload import HostOps
from ascim.utils.config import HardwareConfig, ModelSpec, WorkloadSpec, load_workloads

CLIP_STATISTIC_KEYS = {99.9: "p99_9_abs", 100.0: "max_abs"}  # layer_statistics() keys


class HwMLP(nn.Module):
    """Input encoder (optional) → crossbar layers with stream ReLU on hidden layers.

    Per layer: KCL sum → + bias → output quantizer → ReLU (hidden layers
    only). The neuron output of a layer is the input stream of the next one;
    only the first layer has an input quantizer.

    With a windowed ``workload`` (KWS-TC) the host cuts every clip into
    windows before the chain and averages the per-window outputs after the
    final layer's output quantizer. All windows of a forward pass go through
    the chain as one batch, so they see the same cells (one noise sample per
    forward pass) and the clip statistics cover all windows of the batch.
    """

    def __init__(self, layers: list[CrossbarLinear], relu: list[bool],
                 input_quant: InputQuantizer | None, effects: HwEffects, scheme: str,
                 workload: WorkloadSpec | None = None) -> None:
        super().__init__()
        self.host = HostOps(workload)
        self.layers = nn.ModuleList(layers)
        self.relu = tuple(relu)
        self.input_quant = input_quant
        self.effects, self.scheme = effects, scheme
        self.equalization: dict[str, Any] | None = None   # report of the cross-layer equalization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits of ``x`` ``[batch, n_in]`` (``[batch, frames·coefficients]`` if windowed)."""
        x = self.host.before(x)
        if self.input_quant is not None:
            x = self.input_quant(x)
        for layer, relu in zip(self.layers, self.relu, strict=True):
            x = layer(x)
            if relu:
                x = torch.relu(x)
        return self.host.after(x)

    def set_chip(self, seed: int | None) -> None:
        """Select the evaluation noise instance of every layer."""
        for layer in self.layers:
            if layer.noise is not None:
                layer.noise.set_chip(seed)

    def load_folded_state(self, state: dict[str, torch.Tensor]) -> None:
        """Load a folded float ``nn.Sequential`` state dict (``<i>.weight`` / ``<i>.bias``)."""
        indices = sorted({int(k.split(".")[0]) for k in state})
        if len(indices) != len(self.layers):
            raise ValueError(f"checkpoint has {len(indices)} layers, model has {len(self.layers)}")
        with torch.no_grad():
            for layer, i in zip(self.layers, indices, strict=True):
                layer.weight.copy_(state[f"{i}.weight"])
                layer.bias.copy_(state[f"{i}.bias"])
                layer.refresh_w_absmax()

    def summary(self) -> list[dict[str, Any]]:
        """Per-layer summary (see :meth:`CrossbarLinear.summary`).

        ``levels_after_relu``: a hidden layer's effective activation levels.
        The Stream ReLU removes the negative half of the 2^b_out − 1 output
        levels, leaving 2^(b_out − 1) (b_out = 2 means binary activations).
        """
        out = []
        for layer, relu in zip(self.layers, self.relu, strict=True):
            s = layer.summary()
            s["levels_after_relu"] = (2 ** (s["b_out"] - 1) if relu and s["b_out"] is not None
                                      else None)
            out.append(s)
        return out


def input_clip_tensor(input_clip: dict[str, Any], mode: str, n_in: int) -> torch.Tensor:
    """Clip per input from ``KwsCache.input_clip()``: a scalar or the coefficients tiled over frames."""
    if mode == "global":
        return torch.tensor(float(input_clip["global"]))
    per = torch.tensor(input_clip["per_coefficient"], dtype=torch.float32)
    if n_in % per.numel():
        raise ValueError(f"{n_in} inputs are not a multiple of {per.numel()} coefficients")
    return per.repeat(n_in // per.numel())  # flattened [frames, n_mfcc]: index = frame·n_mfcc + j


def build_hw_mlp(
    spec: ModelSpec,
    hw: HardwareConfig,
    scheme: str,
    effects: HwEffects,
    *,
    state: dict[str, torch.Tensor] | None = None,
    clip_init: list[float] | None = None,
    input_clip: dict[str, Any] | None = None,
    workload: WorkloadSpec | None = None,
) -> HwMLP:
    """Build the hardware model of a dense ``spec``.

    Args:
        state: folded float state dict to start from. With
            ``effects.weight_equalization == "cle"`` it is equalized first
            (:func:`ascim.hw.equalization.equalize_cross_layer`; the report is
            kept in ``model.equalization``).
        clip_init: start value of every layer's output clip (one per layer).
            Statistics of the un-equalized float model do not apply to an
            equalized one; calibrate the clips (``calibrate_clips``).
        input_clip: ``KwsCache.input_clip()`` result; required if ``b_in`` is on.
            ``per_coefficient`` clips are tiled over the frames of one pass; for
            a windowed workload every window has the same coefficient pattern,
            so the clip folds into the shared first-layer weight rows.
        workload: host steps (``configs/workloads.yaml``); windows and average for KWS-TC.
    """
    dense = spec.layers
    if any(l.type != "dense" or l.n_in is None or l.n_out is None for l in dense):
        raise ValueError(f"{spec.name}: build_hw_mlp supports dense layers only")
    if clip_init is not None and len(clip_init) != len(dense):
        raise ValueError(f"clip_init needs {len(dense)} values, got {len(clip_init)}")
    input_quant = None
    if effects.b_in is not None:
        if input_clip is None:
            raise ValueError("b_in is on: input_clip (from KwsCache.input_clip) is required")
        clip = input_clip_tensor(input_clip, effects.input_clip_mode, dense[0].n_in)
        input_quant = InputQuantizer(effects.b_in, clip, dense[0].n_in)
    layers = []
    for i, layer in enumerate(dense):
        last = i == len(dense) - 1
        layers.append(CrossbarLinear(
            layer.n_in, layer.n_out, scheme, hw, effects, layer_index=i,
            quantize_output=effects.quantize_final or not last,
            clip_init=None if clip_init is None else clip_init[i],
            input_scale=input_quant.scale if (i == 0 and input_quant is not None) else None,
        ))
    model = HwMLP(layers, [l.act == "relu" for l in dense], input_quant, effects, scheme,
                  workload)
    if state is not None:
        if effects.weight_equalization == "cle":
            state, model.equalization = equalize_cross_layer(state, list(model.relu))
        model.load_folded_state(state)
    return model


@dataclass(frozen=True)
class HwModelSource:
    """Where a hardware model's start point came from (goes into the run config)."""

    checkpoint: dict[str, str]          # path and SHA-256 of the folded checkpoint
    clip_init: list[float]              # per layer
    clip_statistic: str
    input_clip: dict[str, Any] | None


def clip_init_from_metrics(metrics: dict[str, Any], percentile: float) -> tuple[list[float], str]:
    """Per-layer output clip start values from a float run's validation statistics."""
    key = CLIP_STATISTIC_KEYS.get(percentile)
    if key is None:
        raise ValueError(f"no saved statistic for percentile {percentile}; "
                         f"available: {sorted(CLIP_STATISTIC_KEYS)}")
    stats = metrics["val_layer_statistics_folded"]
    return [float(s[key]) for s in stats], f"{key} of the folded float model on validation"


def hw_model_from_run(
    run_dir: Path | str,
    spec: ModelSpec,
    hw: HardwareConfig,
    scheme: str,
    effects: HwEffects,
    input_clip: dict[str, Any] | None = None,
    checkpoint: LoadedCheckpoint | None = None,
    workload: WorkloadSpec | None = None,
) -> tuple[HwMLP, HwModelSource]:
    """Hardware model started from a float run's folded checkpoint (hash verified).

    ``workload`` defaults to the entry of ``spec.name`` in ``configs/workloads.yaml``.
    """
    checkpoint = checkpoint or load_run_checkpoint(run_dir)
    if workload is None:
        workload = load_workloads().get(spec.name)
    clip_init, statistic = clip_init_from_metrics(checkpoint.run_metrics,
                                                  hw.hw_effects.clip.percentile)
    model = build_hw_mlp(spec, hw, scheme, effects, state=checkpoint.state,
                         clip_init=clip_init, input_clip=input_clip, workload=workload)
    used = input_clip if effects.b_in is not None else None
    return model, HwModelSource(checkpoint.provenance(), clip_init, statistic, used)
