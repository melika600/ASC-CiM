"""Stream quantizers: the output conversion of every layer and the input encoder.

Both are signed and symmetric on [−clip, +clip] with 2^b − 1 levels, so zero is
exact. Gradients use a straight-through estimator: the rounding passes the
gradient unchanged; values beyond the clip get zero gradient.
"""

from __future__ import annotations

import torch
from torch import nn


def symmetric_levels(bits: int) -> int:
    """Number of levels of a ``bits``-bit symmetric quantizer: 2^bits − 1."""
    return 2 ** bits - 1


def quantize_symmetric(x: torch.Tensor, clip: torch.Tensor | float, bits: int) -> torch.Tensor:
    """Quantize ``x`` to 2^bits − 1 uniform levels on [−clip, +clip] (straight-through)."""
    clip = torch.as_tensor(clip, dtype=x.dtype, device=x.device)
    side = 2 ** (bits - 1) - 1          # levels on each side of zero
    clipped = torch.maximum(torch.minimum(x, clip), -clip)
    rounded = torch.round(clipped * side / clip) * clip / side
    return clipped + (rounded - clipped).detach()


def abs_percentile(x: torch.Tensor, percentile: float) -> torch.Tensor:
    """``percentile`` of \\|x\\| over all elements; 100 gives the maximum."""
    magnitude = x.detach().abs().flatten()
    if percentile >= 100.0:
        return magnitude.max()
    k = max(1, int(round(percentile / 100.0 * magnitude.numel())))
    return magnitude.kthvalue(k).values


def mse_optimal_clip(x: torch.Tensor, bits: int, points: int, min_fraction: float) -> torch.Tensor:
    """The clip that minimizes E[(x − Q_bits(x))²] over a grid of candidates.

    Candidates: ``points`` values from ``min_fraction · max|x|`` to ``max|x|``.
    A wide clip wastes levels (rounding error), a narrow one cuts the tails
    (clipping error); the minimum balances the two for the given ``bits``.
    """
    values = x.detach().flatten()
    top = values.abs().max()
    if not bool(top > 0):
        return top
    candidates = torch.linspace(min_fraction, 1.0, points, device=values.device,
                                dtype=values.dtype) * top
    side = 2 ** (bits - 1) - 1
    clip = candidates[:, None]
    clipped = torch.maximum(torch.minimum(values[None, :], clip), -clip)
    error = (values[None, :] - torch.round(clipped * side / clip) * clip / side).pow(2).mean(dim=1)
    return candidates[error.argmin()]


class OutputQuantizer(nn.Module):
    """Output conversion of one layer (neuron M5) with a tracked clip.

    The clip is one value per layer. In training mode it follows an
    exponential moving average of a per-batch statistic
    (``clip ← m·clip + (1 − m)·statistic``); in eval mode it is frozen.
    The statistic is, by ``mode``:

    - ``"ema_mse"``: the clip minimizing E[(x − Q(x))²] for this layer's bits
      (:func:`mse_optimal_clip`);
    - ``"ema_percentile"``: the ``percentile`` of \\|pre-activation\\|.

    Start value: ``clip_init`` if given, else the first training batch.
    Between :meth:`start_calibration` and :meth:`finish_calibration` the clip
    is the plain average of the statistic over the batches seen (the
    calibration pass that sets the start value before fine-tuning).

    After every forward pass ``last_std`` and ``last_fraction_at_clip`` hold
    the output std and the fraction of values at the clip limits (inputs of
    the collapse check, docs/spec.md §5 rule 4).
    """

    def __init__(self, bits: int, momentum: float, percentile: float = 100.0,
                 clip_init: float | None = None, mode: str = "ema_percentile",
                 mse_points: int = 100, mse_min_fraction: float = 0.05) -> None:
        super().__init__()
        if bits < 2:
            raise ValueError(f"bits must be >= 2, got {bits}")
        if clip_init is not None and clip_init <= 0:
            raise ValueError(f"clip_init must be > 0, got {clip_init}")
        if mode not in ("ema_mse", "ema_percentile"):
            raise ValueError(f"unknown clip mode {mode!r}")
        self.bits, self.momentum, self.percentile = bits, momentum, percentile
        self.mode, self.mse_points, self.mse_min_fraction = mode, mse_points, mse_min_fraction
        self._calibration_batches: int | None = None
        self.clip_init = clip_init
        self.register_buffer("clip", torch.tensor(float(clip_init or 0.0)))
        self.register_buffer("initialized", torch.tensor(clip_init is not None))
        self.last_std: torch.Tensor | None = None
        self.last_fraction_at_clip: torch.Tensor | None = None

    @property
    def levels(self) -> int:
        """Number of output levels."""
        return symmetric_levels(self.bits)

    def statistic(self, x: torch.Tensor) -> torch.Tensor:
        """The per-batch clip statistic of ``x`` for this quantizer's mode."""
        if self.mode == "ema_mse":
            return mse_optimal_clip(x, self.bits, self.mse_points, self.mse_min_fraction)
        return abs_percentile(x, self.percentile)

    def start_calibration(self) -> None:
        """Forget the clip; following training-mode batches average their statistic."""
        self._calibration_batches = 0

    def finish_calibration(self) -> None:
        """Return to EMA tracking, starting from the calibrated clip."""
        self._calibration_batches = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Update the clip (training mode only) and quantize ``x``."""
        if self.training:
            statistic = self.statistic(x).to(self.clip.dtype)
            if self._calibration_batches is not None:
                self._calibration_batches += 1
                if self._calibration_batches == 1:
                    self.clip.copy_(statistic)
                else:
                    self.clip.add_((statistic - self.clip) / self._calibration_batches)
                self.initialized.fill_(True)
            elif bool(self.initialized):
                self.clip.mul_(self.momentum).add_((1.0 - self.momentum) * statistic)
            else:
                self.clip.copy_(statistic)
                self.initialized.fill_(True)
        elif not bool(self.initialized):
            raise RuntimeError("OutputQuantizer used in eval mode before its clip was set")
        out = quantize_symmetric(x, self.clip, self.bits)
        with torch.no_grad():
            self.last_std = out.std()
            self.last_fraction_at_clip = (x.abs() >= self.clip).float().mean()
        return out

    def extra_repr(self) -> str:
        return (f"bits={self.bits}, levels={self.levels}, mode={self.mode}, "
                f"clip={float(self.clip):.4g}")


class InputQuantizer(nn.Module):
    """Input encoder (M1) of the first layer: fixed clip, bipolar stream.

    ``clip`` is a scalar (``global``) or one value per input
    (``per_coefficient``, tiled over the frames). The output is the stream in
    units of its full scale, ``u = Q(x / clip) ∈ [−1, 1]``. The first crossbar
    layer stores ``W · diag(clip)`` (see ``CrossbarLinear.input_scale``), so
    ``(W · diag(clip)) · u = W · (clip · Q(x / clip))`` exactly: the clip folds
    into the first-layer weight rows (one crossbar row pair per input).
    """

    def __init__(self, bits: int, clip: torch.Tensor | float, n_in: int) -> None:
        super().__init__()
        if bits < 2:
            raise ValueError(f"bits must be >= 2, got {bits}")
        clip = torch.as_tensor(clip, dtype=torch.float32)
        if clip.ndim not in (0, 1) or (clip.ndim == 1 and clip.numel() != n_in):
            raise ValueError(f"clip must be a scalar or have {n_in} values, got {tuple(clip.shape)}")
        if bool((clip <= 0).any()):
            raise ValueError("input clip must be > 0")
        self.bits = bits
        self.register_buffer("scale", clip.expand(n_in).clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the quantized stream in full-scale units, in [−1, 1]."""
        return quantize_symmetric(x / self.scale, 1.0, self.bits)
