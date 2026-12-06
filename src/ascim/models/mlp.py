"""Float fully connected chains built from ``configs/models.yaml`` layer specs.

Float only, no hardware effects. With ``batchnorm=True`` the hidden layers get
BatchNorm for float training; :func:`fold_batchnorm` then folds it into the
weights and biases. The folded model (``Linear`` + ``ReLU`` only) is what the
mapper sees and where hardware-aware fine-tuning starts.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ascim.utils.config import ModelSpec

ONNX_OPSET = 17


def build_mlp(model: ModelSpec, batchnorm: bool = False) -> nn.Sequential:
    """Build ``Linear`` (+ ``ReLU`` where ``act: relu``) for every layer of ``model``.

    With ``batchnorm=True`` every layer that has a ReLU gets
    ``Linear → BatchNorm1d → ReLU``; the output layer stays a plain ``Linear``.
    No dropout. For KWS-TC this is the per-window chain; the windows and the
    average over them are host-side steps (``ascim.models.workload.host_wrap``,
    ``configs/workloads.yaml``) and not part of the module.
    """
    modules: list[nn.Module] = []
    for layer in model.layers:
        if layer.type != "dense" or layer.n_in is None or layer.n_out is None:
            raise ValueError(
                f"{model.name}.{layer.name}: build_mlp supports dense layers only, "
                f"got type {layer.type!r}"
            )
        modules.append(nn.Linear(layer.n_in, layer.n_out))
        if layer.act == "relu":
            if batchnorm:
                modules.append(nn.BatchNorm1d(layer.n_out))
            modules.append(nn.ReLU())
    return nn.Sequential(*modules)


def fold_batchnorm(model: nn.Sequential) -> nn.Sequential:
    """Return a new chain with every ``BatchNorm1d`` folded into the ``Linear`` before it.

    Uses the running statistics (eval-mode behaviour):
    W' = W · γ/√(var+eps), b' = (b − mean) · γ/√(var+eps) + β.
    """
    folded: list[nn.Module] = []
    for module in model:
        if isinstance(module, nn.BatchNorm1d):
            linear = folded[-1] if folded else None
            if not isinstance(linear, nn.Linear):
                raise ValueError("BatchNorm1d must directly follow a Linear layer")
            if module.running_mean is None or module.running_var is None:
                raise ValueError("BatchNorm1d without running statistics cannot be folded")
            scale = module.weight / torch.sqrt(module.running_var + module.eps)
            with torch.no_grad():
                linear.bias.copy_((linear.bias - module.running_mean) * scale + module.bias)
                linear.weight.mul_(scale[:, None])
        elif isinstance(module, nn.Linear):
            copy = nn.Linear(module.in_features, module.out_features)
            copy.load_state_dict(module.state_dict())
            folded.append(copy.to(module.weight.device))
        elif isinstance(module, nn.ReLU):
            folded.append(nn.ReLU())
        else:
            raise ValueError(f"fold_batchnorm: unsupported module {type(module).__name__}")
    return nn.Sequential(*folded)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(weights, biases)`` of all ``Linear`` layers."""
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return (sum(m.weight.numel() for m in linears), sum(m.bias.numel() for m in linears))


def export_onnx(module: nn.Module, example_input: torch.Tensor, path: Path | str) -> Path:
    """Export ``module`` to ONNX with the TorchScript exporter at ``ONNX_OPSET``."""
    path = Path(path)
    module.eval()
    torch.onnx.export(
        module, (example_input,), str(path), dynamo=False, opset_version=ONNX_OPSET
    )
    return path
