"""Tests for ascim.mapping.onnx_import."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from ascim.mapping.onnx_import import (
    ImportedModel,
    UnsupportedOpError,
    import_onnx,
    to_model_spec,
)
from ascim.mapping.tiles import map_model
from ascim.models.mlp import ONNX_OPSET, build_mlp, export_onnx
from ascim.utils.config import HardwareConfig, ModelSpec, load_hardware, load_models

HW: HardwareConfig = load_hardware()
MODELS: dict[str, ModelSpec] = load_models(HW)


# ------------------- export from PyTorch equals the YAML-spec results ------------------- #
@pytest.mark.parametrize(
    ("name", "tiles"),
    [("kws_fc", {"A": 12, "B": 6}), ("ae_640", {"A": 35, "B": 18}),
     ("kws_tc", {"A": 5, "B": 4})],
)
def test_export_reproduces_t2(tmp_path: Path, name: str, tiles: dict[str, int]) -> None:
    spec = MODELS[name]
    n_in = spec.layers[0].n_in
    assert n_in is not None
    path = export_onnx(build_mlp(spec), torch.zeros(1, n_in), tmp_path / f"{name}.onnx")
    imported = import_onnx(path)

    assert imported.opset == ONNX_OPSET == 17
    assert imported.source == str(path)
    assert [layer.name for layer in imported.layers] == [
        f"L{i}" for i in range(1, len(spec.layers) + 1)]
    assert all(layer.has_bias and layer.onnx_nodes for layer in imported.layers)
    assert [(layer.n_in, layer.n_out, layer.act) for layer in imported.layers] == [
        (layer.n_in, layer.n_out, layer.act) for layer in spec.layers]

    from_onnx = to_model_spec(imported, name, spec.role, spec.role_reason)
    assert from_onnx.weights == spec.weights
    for scheme in ("A", "B"):
        got = map_model(from_onnx, scheme, HW)
        want = map_model(spec, scheme, HW)
        assert got.tiles == want.tiles == tiles[scheme] == spec.expected_tiles[scheme]
        # exact equality of every per-layer result (r, c, tiles, per-tile usage, ...),
        # layer names aside (ONNX layers are L1, L2, ... by order)
        assert len(got.layers) == len(want.layers)
        for g, w in zip(got.layers, want.layers, strict=True):
            assert dataclasses.replace(g, name=w.name) == w
        assert dataclasses.replace(got, layers=want.layers) == want


# ------------------------------ hand-built graphs ------------------------------ #
def _model(nodes: list[onnx.NodeProto], inits: dict[str, np.ndarray], n_in: int,
           n_out: int, extra_inputs: tuple[tuple[str, int], ...] = ()) -> onnx.ModelProto:
    graph = helper.make_graph(
        nodes, "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, n_in])]
        + [helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, d]) for n, d in extra_inputs],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, n_out])],
        [numpy_helper.from_array(a.astype(np.float32), name) for name, a in inits.items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)])


def _two_layer(form: str) -> onnx.ModelProto:
    """300 -> 130 (ReLU) -> 12 in one of three equivalent ONNX forms."""
    n = [(300, 130), (130, 12)]
    inits: dict[str, np.ndarray] = {}
    nodes: list[onnx.NodeProto] = []
    prev = "x"
    for k, (n_in, n_out) in enumerate(n, start=1):
        out = "y" if k == 2 else f"h{k}"
        inits[f"b{k}"] = np.zeros(n_out)
        if form == "gemm_transB1":
            inits[f"w{k}"] = np.zeros((n_out, n_in))
            nodes.append(helper.make_node("Gemm", [prev, f"w{k}", f"b{k}"], [f"z{k}"],
                                          name=f"fc{k}", transB=1))
        elif form == "gemm_transB0":
            inits[f"w{k}"] = np.zeros((n_in, n_out))
            nodes.append(helper.make_node("Gemm", [prev, f"w{k}", f"b{k}"], [f"z{k}"],
                                          name=f"fc{k}"))
        else:  # matmul_add
            inits[f"w{k}"] = np.zeros((n_in, n_out))
            nodes.append(helper.make_node("MatMul", [prev, f"w{k}"], [f"m{k}"], name=f"fc{k}"))
            nodes.append(helper.make_node("Add", [f"m{k}", f"b{k}"], [f"z{k}"], name=f"add{k}"))
        if k == 1:
            nodes.append(helper.make_node("Relu", [f"z{k}"], [out], name="relu1"))
        else:
            nodes.append(helper.make_node("Identity", [f"z{k}"], [out], name="out"))
        prev = out
    return _model(nodes, inits, 300, 12)


def _strip_nodes(imported: ImportedModel) -> list[tuple]:
    return [(layer.name, layer.n_in, layer.n_out, layer.act, layer.has_bias)
            for layer in imported.layers]


def test_all_onnx_forms_give_the_same_mapping() -> None:
    forms = ["gemm_transB1", "gemm_transB0", "matmul_add"]
    imported = {form: import_onnx(_two_layer(form)) for form in forms}
    for form in forms:
        onnx.checker.check_model(_two_layer(form))
        assert _strip_nodes(imported[form]) == [
            ("L1", 300, 130, "relu", True), ("L2", 130, 12, "none", True)], form
    assert imported["gemm_transB1"].layers[0].onnx_nodes == ("fc1", "relu1")
    assert imported["matmul_add"].layers[0].onnx_nodes == ("fc1", "add1", "relu1")
    for scheme, tiles in (("A", 10 + 3), ("B", 6 + 2)):
        mappings = [map_model(to_model_spec(imported[form], "m"), scheme, HW) for form in forms]
        assert mappings[0].tiles == tiles
        assert all(dataclasses.replace(m, layers=mappings[0].layers) == mappings[0]
                   and m.layers == mappings[0].layers for m in mappings)


def test_matmul_without_bias() -> None:
    model = _model([helper.make_node("MatMul", ["x", "w"], ["y"], name="fc")],
                   {"w": np.zeros((20, 5))}, 20, 5)
    (layer,) = import_onnx(model).layers
    assert (layer.n_in, layer.n_out, layer.act, layer.has_bias) == (20, 5, "none", False)


def test_inconsistent_chain_names_both_layers() -> None:
    model = _model(
        [helper.make_node("MatMul", ["x", "w1"], ["h"], name="first"),
         helper.make_node("MatMul", ["h", "w2"], ["y"], name="second")],
        {"w1": np.zeros((20, 8)), "w2": np.zeros((9, 4))}, 20, 4)
    with pytest.raises(UnsupportedOpError, match=r"L1 \('first'\).*8 outputs.*L2 \('second'\).*9 inputs"):
        import_onnx(model)


# --------------------------------- rejections --------------------------------- #
class _Lstm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(10, 16, batch_first=True)
        self.fc = nn.Linear(16, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


class _Skip(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(32, 32)
        self.b = nn.Linear(32, 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.a(x))
        return h + self.b(h)


@pytest.mark.filterwarnings("ignore")
def test_lstm_is_rejected(tmp_path: Path) -> None:
    path = export_onnx(_Lstm(), torch.zeros(1, 5, 10), tmp_path / "lstm.onnx")
    with pytest.raises(UnsupportedOpError, match=r"recurrent op\(s\) LSTM") as err:
        import_onnx(path)
    assert "cannot be mapped" in str(err.value)


def test_conv_is_rejected(tmp_path: Path) -> None:
    path = export_onnx(nn.Conv1d(4, 8, 3), torch.zeros(1, 4, 16), tmp_path / "conv.onnx")
    with pytest.raises(UnsupportedOpError, match=r"convolution op\(s\) Conv.*models\.yaml"):
        import_onnx(path)


def test_skip_connection_is_rejected(tmp_path: Path) -> None:
    path = export_onnx(_Skip(), torch.zeros(1, 32), tmp_path / "skip.onnx")
    with pytest.raises(UnsupportedOpError, match="not a single chain"):
        import_onnx(path)


def test_unfolded_batchnorm_is_rejected() -> None:
    ones = np.ones(8)
    model = _model(
        [helper.make_node("Gemm", ["x", "w", "b"], ["z"], name="fc", transB=1),
         helper.make_node("BatchNormalization", ["z", "s", "o", "m", "v"], ["y"], name="bn")],
        {"w": np.zeros((8, 20)), "b": np.zeros(8), "s": ones, "o": ones, "m": ones, "v": ones},
        20, 8)
    with pytest.raises(UnsupportedOpError, match="fold BatchNorm"):
        import_onnx(model)


def test_non_constant_weight_is_rejected() -> None:
    model = _model([helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")], {}, 20, 5,
                   extra_inputs=(("w", 5),))
    with pytest.raises(UnsupportedOpError, match="one input"):
        import_onnx(model)
    # weight computed inside the graph (dynamic), single graph input
    model = _model(
        [helper.make_node("Relu", ["x"], ["w"], name="dyn"),
         helper.make_node("MatMul", ["x", "w"], ["y"], name="mm")], {}, 20, 20)
    with pytest.raises(UnsupportedOpError, match="not a single chain|dynamic tensors"):
        import_onnx(model)


@pytest.mark.parametrize(
    ("node", "match"),
    [
        (helper.make_node("Gemm", ["x", "w", "b"], ["y"], name="g", alpha=0.5), "alpha = 1"),
        (helper.make_node("Gemm", ["x", "w", "b"], ["y"], name="g", transA=1), "transA = 0"),
        (helper.make_node("Sigmoid", ["x"], ["y"], name="sig"), r"unsupported op\(s\) Sigmoid"),
        (helper.make_node("Relu", ["x"], ["y"], name="r"), "must directly follow"),
    ],
)
def test_other_rejections(node: onnx.NodeProto, match: str) -> None:
    model = _model([node], {"w": np.zeros((20, 20)), "b": np.zeros(20)}, 20, 20)
    with pytest.raises(UnsupportedOpError, match=match):
        import_onnx(model)
