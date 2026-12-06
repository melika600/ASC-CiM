"""ONNX import and op validation for the L2 mapper.

Accepts a single chain of fully connected layers:

- ``Gemm`` (transB 0 or 1) or ``MatMul`` with a constant weight, optionally
  followed by a constant ``Add`` (bias) → one crossbar layer;
- ``Relu`` → stream ReLU (M7) of the preceding layer;
- ``Flatten`` / ``Identity`` → host-side no-ops.

Everything else raises :class:`UnsupportedOpError`: recurrent and
control-flow/dynamic ops, ``Conv`` (DS-CNN is mapped from models.yaml only),
unfolded ``BatchNormalization``, non-constant weights and graphs that are not
a single chain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import onnx

from ascim.utils.config import LayerSpec, ModelSpec

RECURRENT_OPS = frozenset({"LSTM", "GRU", "RNN"})
DYNAMIC_OPS = frozenset({"Loop", "If", "Scan", "NonZero", "SequenceMap"})
CONV_OPS = frozenset({"Conv", "ConvTranspose", "ConvInteger", "QLinearConv"})
PASS_THROUGH_OPS = frozenset({"Flatten", "Identity"})
SUPPORTED_OPS = frozenset({"Gemm", "MatMul", "Add", "Relu", "Constant"}) | PASS_THROUGH_OPS
ROLE_UNASSIGNED = "unassigned"


class UnsupportedOpError(ValueError):
    """The ONNX graph contains an op or structure the fabric cannot map."""


@dataclass(frozen=True)
class ImportedLayer:
    """One crossbar layer found in an ONNX graph.

    ``name`` is ``L1``, ``L2``, ... by order; ``onnx_nodes`` are the original
    node names (weight op, bias ``Add`` and ``Relu`` if present).
    """

    name: str
    n_in: int
    n_out: int
    act: str
    has_bias: bool
    onnx_nodes: tuple[str, ...]


@dataclass(frozen=True)
class ImportedModel:
    """Result of :func:`import_onnx`."""

    layers: tuple[ImportedLayer, ...]
    opset: int
    source: str | None


def _label(node: onnx.NodeProto) -> str:
    return f"{node.op_type} (node {node.name!r})" if node.name else node.op_type


def _check_ops(nodes: list[onnx.NodeProto]) -> None:
    """Reject unsupported ops; the most specific reason is reported first."""
    groups = (
        (RECURRENT_OPS, "recurrent op(s) {ops} cannot be mapped: the fabric has no "
                        "state or activation history between layers"),
        (DYNAMIC_OPS, "control-flow/dynamic op(s) {ops} cannot be mapped to tiles"),
        (CONV_OPS, "convolution op(s) {ops} are not imported from ONNX: DS-CNN is "
                   "mapped from configs/models.yaml only (tile counts)"),
        (frozenset({"BatchNormalization"}),
         "{ops}: fold BatchNorm into weights and bias before mapping"),
    )
    for ops, message in groups:
        found = [_label(n) for n in nodes if n.op_type in ops]
        if found:
            raise UnsupportedOpError(message.format(ops=", ".join(found)))
    other = [_label(n) for n in nodes if n.op_type not in SUPPORTED_OPS]
    if other:
        raise UnsupportedOpError(
            f"unsupported op(s) {', '.join(other)}; supported: "
            f"{', '.join(sorted(SUPPORTED_OPS - {'Constant'}))}"
        )


def _attributes(node: onnx.NodeProto) -> dict[str, object]:
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


def import_onnx(model: onnx.ModelProto | Path | str) -> ImportedModel:
    """Validate an ONNX model and extract its chain of fully connected layers.

    Raises:
        UnsupportedOpError: for any unsupported op or graph structure, or if
            consecutive layers have inconsistent sizes.
    """
    source = None
    if not isinstance(model, onnx.ModelProto):
        source = str(model)
        model = onnx.load(source)
    graph = model.graph
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 0)
    nodes = list(graph.node)
    _check_ops(nodes)

    # constant tensors: initializers and Constant nodes -> shape
    constants: dict[str, tuple[int, ...]] = {
        init.name: tuple(init.dims) for init in graph.initializer
    }
    for node in nodes:
        if node.op_type == "Constant":
            value = _attributes(node).get("value")
            if not isinstance(value, onnx.TensorProto):
                raise UnsupportedOpError(f"{_label(node)}: only tensor constants are supported")
            constants[node.output[0]] = tuple(value.dims)
    compute = [n for n in nodes if n.op_type != "Constant"]

    inputs = [i.name for i in graph.input if i.name not in constants]
    outputs = [o.name for o in graph.output]
    if len(inputs) != 1 or len(outputs) != 1:
        raise UnsupportedOpError(
            f"expected one input and one output stream, got inputs {inputs} and outputs {outputs}"
        )
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in compute:
        for name in node.input:
            if name and name not in constants:
                consumers.setdefault(name, []).append(node)

    def const_shape(node: onnx.NodeProto, name: str, what: str) -> tuple[int, ...]:
        if name not in constants:
            raise UnsupportedOpError(
                f"{_label(node)}: {what} {name!r} is not a constant; only fixed "
                "(programmed) weights can be mapped"
            )
        return constants[name]

    layers: list[dict] = []
    state = "start"  # start | weight (bias Add allowed) | linear (Relu allowed) | act
    current = inputs[0]
    visited = 0
    while True:
        users = consumers.get(current, [])
        if current == outputs[0]:
            if users:
                raise UnsupportedOpError(
                    f"not a single chain: output {current!r} also feeds "
                    f"{', '.join(_label(n) for n in users)}"
                )
            break
        if len(users) != 1:
            detail = (f"feeds {len(users)} nodes ({', '.join(_label(n) for n in users)})"
                      if users else "is not used")
            raise UnsupportedOpError(
                f"not a single chain (branch or skip connection): tensor {current!r} {detail}"
            )
        node = users[0]
        visited += 1
        dynamic = [n for n in node.input if n and n not in constants]
        if dynamic != [current]:
            raise UnsupportedOpError(
                f"{_label(node)}: combines dynamic tensors {dynamic}; only a chain "
                "with constant weights can be mapped"
            )
        op = node.op_type
        if op == "Gemm":
            attrs = _attributes(node)
            if node.input[0] != current:
                raise UnsupportedOpError(f"{_label(node)}: the data stream must be input A")
            if (attrs.get("alpha", 1.0), attrs.get("beta", 1.0), attrs.get("transA", 0)) != (1.0, 1.0, 0):
                raise UnsupportedOpError(
                    f"{_label(node)}: only alpha = 1, beta = 1, transA = 0 are supported"
                )
            trans_b = attrs.get("transB", 0)
            shape = const_shape(node, node.input[1], "weight")
            if len(shape) != 2 or trans_b not in (0, 1):
                raise UnsupportedOpError(f"{_label(node)}: weight must be 2-D, got shape {shape}")
            n_in, n_out = (shape[1], shape[0]) if trans_b else shape
            has_bias = len(node.input) > 2 and bool(node.input[2])
            if has_bias:
                _check_bias(node, const_shape(node, node.input[2], "bias"), n_out)
            layers.append({"n_in": n_in, "n_out": n_out, "act": "none",
                           "has_bias": has_bias, "nodes": [node.name]})
            state = "linear"
        elif op == "MatMul":
            if node.input[0] != current:
                raise UnsupportedOpError(
                    f"{_label(node)}: the weight must be the right operand (x · W)"
                )
            shape = const_shape(node, node.input[1], "weight")
            if len(shape) != 2:
                raise UnsupportedOpError(f"{_label(node)}: weight must be 2-D, got shape {shape}")
            layers.append({"n_in": shape[0], "n_out": shape[1], "act": "none",
                           "has_bias": False, "nodes": [node.name]})
            state = "weight"
        elif op == "Add":
            if state != "weight":
                raise UnsupportedOpError(
                    f"{_label(node)}: a constant Add is only supported as the bias "
                    "directly after a MatMul"
                )
            other = next(n for n in node.input if n != current)
            _check_bias(node, constants[other], layers[-1]["n_out"])
            layers[-1]["has_bias"] = True
            layers[-1]["nodes"].append(node.name)
            state = "linear"
        elif op == "Relu":
            if state not in ("weight", "linear"):
                raise UnsupportedOpError(
                    f"{_label(node)}: Relu must directly follow a MatMul/Gemm layer"
                )
            layers[-1]["act"] = "relu"
            layers[-1]["nodes"].append(node.name)
            state = "act"
        else:  # Flatten / Identity: host-side no-op
            state = "act" if state != "start" else "start"
        current = node.output[0]

    if visited != len(compute):
        raise UnsupportedOpError(
            f"not a single chain: {len(compute) - visited} node(s) are not on the "
            "path from the input to the output"
        )
    if not layers:
        raise UnsupportedOpError("the graph contains no MatMul/Gemm layer to map")

    result = tuple(
        ImportedLayer(f"L{i}", d["n_in"], d["n_out"], d["act"], d["has_bias"], tuple(d["nodes"]))
        for i, d in enumerate(layers, start=1)
    )
    for a, b in zip(result, result[1:]):
        if a.n_out != b.n_in:
            raise UnsupportedOpError(
                f"inconsistent chain: layer {a.name} ({a.onnx_nodes[0]!r}) has "
                f"{a.n_out} outputs but layer {b.name} ({b.onnx_nodes[0]!r}) has {b.n_in} inputs"
            )
    return ImportedModel(layers=result, opset=opset, source=source)


def _check_bias(node: onnx.NodeProto, shape: tuple[int, ...], n_out: int) -> None:
    if math.prod(shape) != n_out:
        raise UnsupportedOpError(
            f"{_label(node)}: bias shape {shape} does not match {n_out} outputs"
        )


def to_model_spec(
    imported: ImportedModel,
    name: str,
    role: str = ROLE_UNASSIGNED,
    role_reason: str | None = None,
) -> ModelSpec:
    """Turn an imported chain into a :class:`ModelSpec` for the tile mapper."""
    layers = tuple(
        LayerSpec(name=layer.name, type="dense", act=layer.act, positions=1,
                  expected={}, n_in=layer.n_in, n_out=layer.n_out)
        for layer in imported.layers
    )
    return ModelSpec(
        name=name,
        description=f"imported from ONNX ({imported.source or 'in-memory model'})",
        weights=sum(layer.weights for layer in layers),
        expected_tiles={},
        layers=layers,
        role=role,
        role_reason=role_reason,
    )
