"""Export a float run's BatchNorm-folded checkpoint to ONNX (input of ``scripts/map.py --onnx``).

Usage:
    python scripts/export_onnx.py --run runs/<float run> [--name kws_fc]

Loads ``<run>/checkpoints/folded.pt`` (SHA-256 checked against the run's
``metrics.json``) into the dense chain of the run's model, without BatchNorm
(it is already folded into the weights and biases), and exports it with the
TorchScript exporter (``dynamo=False``, ``opset_version=17``). The file is
written to its own run directory ``runs/<timestamp>_export_onnx_<name>_<suffix>/``
together with the provenance: git commit, the checkpoint's path and SHA-256,
and the MD5 and SHA-256 of the ``.onnx`` file (``metrics.json``).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
import yaml

from ascim.models.mlp import ONNX_OPSET, build_mlp, export_onnx
from ascim.utils.checkpoint import file_sha256, load_run_checkpoint
from ascim.utils.config import load_hardware, load_models
from ascim.utils.logging import get_logger
from ascim.utils.provenance import DEFAULT_RUNS_ROOT, create_run_dir, write_metrics


def file_md5(path: Path) -> str:
    """MD5 of a file (hex)."""
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 - a file fingerprint


def export_run(run: Path, name: str | None = None, runs_root: Path | None = None) -> Path:
    """Export the folded checkpoint of float run ``run``; return the ``.onnx`` path."""
    config = yaml.safe_load((run / "config.yaml").read_text())
    model_name = config["model"]["name"] if isinstance(config["model"], dict) else config["model"]
    spec = load_models(load_hardware())[model_name]
    name = name or model_name
    checkpoint = load_run_checkpoint(run)
    model = build_mlp(spec, batchnorm=False)          # the folded chain: Linear (+ ReLU) only
    model.load_state_dict(checkpoint.state)
    run_config = {
        "task": "export_onnx", "name": name, "model": model_name, "float_run": run.name,
        "checkpoint": checkpoint.provenance(), "batchnorm": "folded into weights and biases",
        "exporter": "torch.onnx.export, TorchScript (dynamo=False)", "opset_version": ONNX_OPSET,
        "example_input_shape": [1, spec.layers[0].n_in],
    }
    out_dir = create_run_dir(f"export_onnx_{name}", run_config, seed=0, runs_root=runs_root)
    log = get_logger(out_dir).info
    path = export_onnx(model, torch.zeros(1, spec.layers[0].n_in), out_dir / f"{name}.onnx")
    commit = (out_dir / "git_commit").read_text().strip()
    write_metrics(out_dir, {
        "onnx_file": path.name, "onnx_md5": file_md5(path), "onnx_sha256": file_sha256(path),
        "onnx_bytes": path.stat().st_size, "git_commit": commit,
        "checkpoint": checkpoint.provenance(), "opset_version": ONNX_OPSET,
        "layers": [[layer.n_in, layer.n_out] for layer in spec.layers],
    })
    log(f"{model_name}: {path} (md5 {file_md5(path)}), from {checkpoint.path}")
    return path


def main() -> Path:
    """Export and return the ``.onnx`` path."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="float run directory")
    parser.add_argument("--name", help="file / model name (default: the run's model)")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    args = parser.parse_args()
    path = export_run(args.run, args.name, args.runs_root)
    print(f"onnx: {path}")
    return path


if __name__ == "__main__":
    main()
