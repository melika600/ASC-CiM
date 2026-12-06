"""One operating point of the hardware effects (docs/spec.md §3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from ascim.utils.config import (
    B_LEVEL_MODES,
    CLIP_MODES,
    INPUT_CLIP_MODES,
    WEIGHT_EQUALIZATION_MODES,
    WEIGHT_RANGE_MODES,
    HardwareConfig,
)


@dataclass(frozen=True)
class HwEffects:
    """Hardware effects of a model; ``None`` switches an effect off (float).

    Attributes:
        b_out: bits of every layer's output conversion (neuron M5).
        b_in: bits of the first layer's input (input encoder M1).
        b_w: bits per crossbar cell.
        sigma: cell noise std as a fraction of the cell full scale
            (``w_max_cell``); ``None`` and ``0.0`` both mean no noise.
        quantize_final: apply ``b_out`` to the last layer too (ablation flag).
        input_clip_mode: ``"global"`` (one input clip) or ``"per_coefficient"``.
        weight_range: how the layer's weight scale ``w_absmax`` is set:
            ``"mse"`` (the scale minimizing ‖W − Q(W)‖² for the scheme's level
            grid; the ``hardware.yaml`` default), ``"max"`` (max \\|W\\|) or
            ``"percentile"`` (``weight_percentile`` of \\|W\\|). Weights beyond
            the scale saturate. Acts on the cells, so it matters only when
            ``b_w`` or ``sigma`` is on.
        clip_mode: output clip statistic: ``"ema_mse"`` (the clip minimizing
            E[(x − Q(x))²]; the ``hardware.yaml`` default) or
            ``"ema_percentile"``.

        weight_equalization: ``"none"`` or ``"cle"``: cross-layer
            equalization of the folded checkpoint before it is loaded
            (:mod:`ascim.hw.equalization`); the float function is unchanged.

    A bare ``HwEffects()`` is the float model; its option fields keep the
    plain variants (``max``, ``ema_percentile``). The operating defaults come
    from ``configs/hardware.yaml`` through :meth:`from_defaults`.
        b_w_levels_b: Scheme B level grid: ``"odd"`` (2^b_w − 1 levels, zero
            weight exact) or ``"full"`` (2^b_w levels, no zero weight).
    """

    b_out: int | None = None
    b_in: int | None = None
    b_w: int | None = None
    sigma: float | None = None
    quantize_final: bool = True
    input_clip_mode: str = "global"
    weight_range: str = "max"
    weight_percentile: float = 99.9
    b_w_levels_b: str = "odd"
    clip_mode: str = "ema_percentile"
    weight_equalization: str = "none"

    def __post_init__(self) -> None:
        for name in ("b_out", "b_in"):
            bits = getattr(self, name)
            if bits is not None and bits < 2:
                raise ValueError(f"{name} must be >= 2 bits (or None), got {bits}")
        if self.b_w is not None and self.b_w < 1:
            raise ValueError(f"b_w must be >= 1 bit (or None), got {self.b_w}")
        if self.sigma is not None and self.sigma < 0:
            raise ValueError(f"sigma must be >= 0 (or None), got {self.sigma}")
        if self.input_clip_mode not in INPUT_CLIP_MODES:
            raise ValueError(f"input_clip_mode must be one of {list(INPUT_CLIP_MODES)}")
        if self.weight_range not in WEIGHT_RANGE_MODES:
            raise ValueError(f"weight_range must be one of {list(WEIGHT_RANGE_MODES)}")
        if not 50.0 <= self.weight_percentile <= 100.0:
            raise ValueError("weight_percentile must be in [50, 100]")
        if self.clip_mode not in CLIP_MODES:
            raise ValueError(f"clip_mode must be one of {list(CLIP_MODES)}")
        if self.b_w_levels_b not in B_LEVEL_MODES:
            raise ValueError(f"b_w_levels_b must be one of {list(B_LEVEL_MODES)}")
        if self.weight_equalization not in WEIGHT_EQUALIZATION_MODES:
            raise ValueError(
                f"weight_equalization must be one of {list(WEIGHT_EQUALIZATION_MODES)}")

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form for run configs and metrics.

        ``weight_equalization`` is left out when it is ``"none"``, so runs
        made before the option existed keep their resolved config and hash.
        """
        out = asdict(self)
        if self.weight_equalization == "none":
            del out["weight_equalization"]
        return out

    @property
    def noisy(self) -> bool:
        """True if cell noise is on."""
        return self.sigma is not None and self.sigma > 0

    @property
    def all_off(self) -> bool:
        """True if the model is the float model."""
        return (self.b_out is None and self.b_in is None and self.b_w is None
                and not self.noisy)

    @classmethod
    def from_defaults(cls, hw: HardwareConfig, **overrides: Any) -> HwEffects:
        """The default operating point of ``configs/hardware.yaml``, with overrides."""
        d = hw.hw_effects.defaults
        base = cls(b_out=d.b_out, b_in=d.b_in, b_w=d.b_w, sigma=d.sigma,
                   input_clip_mode=hw.hw_effects.input_clip.mode,
                   weight_range=hw.hw_effects.weight_range.mode,
                   weight_percentile=hw.hw_effects.weight_range.percentile,
                   b_w_levels_b=hw.hw_effects.b_w_levels_b,
                   clip_mode=hw.hw_effects.clip.mode,
                   weight_equalization=hw.hw_effects.weight_equalization)
        return replace(base, **overrides)
