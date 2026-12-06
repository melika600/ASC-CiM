"""Cross-layer equalization of a folded float model (weight-range equalization before mapping).

Nagel et al., "Data-Free Quantization through Weight Equalization and Bias
Correction", ICCV 2019. For a layer l followed by a ReLU and the next layer
l+1, scaling neuron j of layer l by 1/s_j and its fan-out weights in layer l+1
by s_j (s_j > 0) leaves the float function unchanged, because
ReLU(a/s) = ReLU(a)/s. The scales

    s_j = sqrt(r_l,j / r_{l+1},j),
    r_l,j = max |row j of W_l|,  r_{l+1},j = max |column j of W_{l+1}|,

make both ranges equal to sqrt(r_l,j · r_{l+1},j), so one conductance mapping
per layer (``w_absmax``) fits every neuron. Only the weight equalization of
the paper is implemented (no bias absorption and no bias correction).

Folding BatchNorm with a negative γ flips the sign of the folded row; the
scales here come from absolute maxima and are positive, so no sign handling
is needed. A neuron with an all-zero row or an all-zero fan-out column (dead
neuron) keeps s_j = 1.

The network input (first layer's columns) and the network output (last
layer's rows) keep their scale. Every hidden layer's pre-activation of neuron
j is divided by s_j, so output clips taken from the un-equalized float model
do not apply; the hardware model calibrates its clips itself.
"""

from __future__ import annotations

from typing import Any

import torch

EQUALIZATION_MODES = ("none", "cle")
MAX_SWEEPS = 20          # cap on the passes over all layer pairs
TOLERANCE = 1e-3         # stop when every scale of a pass is within this of 1 (ranges equal to 0.1 %)


def layer_indices(state: dict[str, torch.Tensor]) -> list[int]:
    """Indices ``i`` of the ``<i>.weight`` / ``<i>.bias`` entries of a folded state dict."""
    return sorted({int(key.split(".")[0]) for key in state})


def weight_spread(state: dict[str, torch.Tensor]) -> list[dict[str, float]]:
    """Per layer: how unevenly the weights use the layer's range.

    ``max_over_std``: max \\|W\\| / std(W). ``row_spread``: largest / smallest
    per-output-neuron range max \\|row\\| (rows that are all zero are left out).
    """
    out = []
    for i in layer_indices(state):
        w = state[f"{i}.weight"].double()
        rows = w.abs().amax(dim=1)
        rows = rows[rows > 0]
        out.append({"max_abs": float(w.abs().max()), "std": float(w.std()),
                    "max_over_std": float(w.abs().max() / w.std()),
                    "row_spread": float(rows.max() / rows.min())})
    return out


def equalize_cross_layer(
    state: dict[str, torch.Tensor], relu: list[bool], max_sweeps: int = MAX_SWEEPS,
    tolerance: float = TOLERANCE,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Cross-layer equalization of a folded dense chain; the float function is unchanged.

    Args:
        state: folded state dict (``<i>.weight`` ``[n_out, n_in]``, ``<i>.bias``).
        relu: per layer, whether a ReLU follows it. A pair (l, l+1) is
            equalized only if layer l has a ReLU.
        max_sweeps: cap on the passes over all pairs.
        tolerance: a pass with every scale within ``tolerance`` of 1 ends the
            iteration ("the ranges stopped changing").
            Reaching ``max_sweeps`` first is not an error: every pass is an
            exact reparametrization, the ranges are just not fully equal yet
            (``converged`` is False and ``max_scale_change`` says how far).

    Returns:
        ``(new state, report)``. The computation is in float64; the result
        has the dtype of the input. ``report``: ``sweeps``, ``converged``,
        ``max_scale_change`` (of the last pass), ``pairs`` (layer positions
        ``[l, l+1]`` equalized), ``dead_neurons`` (kept at s = 1), ``scale``
        (per equalized layer: min and max of the accumulated s_j) and the
        :func:`weight_spread` ``before`` and ``after``.
    """
    indices = layer_indices(state)
    if len(relu) != len(indices):
        raise ValueError(f"relu has {len(relu)} entries, the state has {len(indices)} layers")
    weights = [state[f"{i}.weight"].double().clone() for i in indices]
    biases = [state[f"{i}.bias"].double().clone() for i in indices]
    pairs = [l for l in range(len(indices) - 1) if relu[l]]
    total = {l: torch.ones(weights[l].shape[0], dtype=torch.float64) for l in pairs}
    dead = 0
    sweeps, change = 0, 0.0
    for sweeps in range(1, max_sweeps + 1):
        change, dead = 0.0, 0
        for l in pairs:
            r_out = weights[l].abs().amax(dim=1)          # range of neuron j in layer l
            r_in = weights[l + 1].abs().amax(dim=0)       # range of its fan-out in layer l+1
            alive = (r_out > 0) & (r_in > 0)
            dead += int((~alive).sum())
            s = torch.where(alive, torch.sqrt(r_out / r_in.clamp_min(1e-300)),
                            torch.ones_like(r_out))
            weights[l] /= s[:, None]
            biases[l] /= s
            weights[l + 1] *= s[None, :]
            total[l] *= s
            change = max(change, float((s - 1).abs().max()))
        if change <= tolerance:
            break
    new = dict(state)
    for i, w, b in zip(indices, weights, biases, strict=True):
        new[f"{i}.weight"] = w.to(state[f"{i}.weight"].dtype)
        new[f"{i}.bias"] = b.to(state[f"{i}.bias"].dtype)
    report = {
        "sweeps": sweeps if pairs else 0, "converged": change <= tolerance,
        "max_scale_change": change, "pairs": [[l, l + 1] for l in pairs], "dead_neurons": dead,
        "scale": {str(l): {"min": float(s.min()), "max": float(s.max())}
                  for l, s in total.items()},
        "before": weight_spread(state), "after": weight_spread(new),
    }
    return new, report
