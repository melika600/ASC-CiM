"""Host-side steps around the chip chain (``configs/workloads.yaml``).

KWS-TC (docs/overview.md §1): the host cuts the normalized ``[frames, n_mfcc]``
features into overlapping windows, every window is one pass through the same
chain, and the host averages the outputs of the passes. Models without a
``window`` op (KWS-FC) get no wrapper: their input is already the flat vector.
"""

from __future__ import annotations

import torch
from torch import nn

from ascim.utils.config import WorkloadSpec, n_windows


class HostOps(nn.Module):
    """The host steps of a workload: ``before`` the chip chain and ``after`` it. No parameters."""

    def __init__(self, workload: WorkloadSpec | None) -> None:
        super().__init__()
        self.workload = workload
        self.window = None if workload is None else workload.window
        self.passes = 1 if self.window is None else n_windows(self.window)

    def before(self, x: torch.Tensor) -> torch.Tensor:
        """``[N, frames·coefficients]`` → ``[N·passes, window_frames·coefficients]``.

        Rows ``N·k … `` are ordered clip by clip: row ``n·passes + k`` is
        window ``k`` of clip ``n``; inside a window, index = frame·coefficients + j.
        """
        if self.window is None:
            return x
        w = self.window
        frames, coefficients = w["frames"], w["coefficients"]
        if x.shape[1] != frames * coefficients:
            raise ValueError(f"expected {frames * coefficients} features per clip, got {x.shape[1]}")
        windows = x.reshape(x.shape[0], frames, coefficients).unfold(
            1, w["window_frames"], w["stride_frames"])       # [N, passes, coefficients, window_frames]
        return windows.permute(0, 1, 3, 2).reshape(
            x.shape[0] * self.passes, w["window_frames"] * coefficients)

    def after(self, y: torch.Tensor) -> torch.Tensor:
        """``[N·passes, n_out]`` → ``[N, n_out]``: mean over the passes of a clip."""
        if self.window is None:
            return y
        return y.reshape(-1, self.passes, y.shape[1]).mean(dim=1)


class HostWrapped(nn.Module):
    """``after(core(before(x)))``: the float chain with its host steps."""

    def __init__(self, core: nn.Module, workload: WorkloadSpec) -> None:
        super().__init__()
        self.core = core
        self.host = HostOps(workload)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Per-clip output of ``x`` ``[N, frames·coefficients]``."""
        return self.host.after(self.core(self.host.before(x)))


def host_wrap(core: nn.Module, workload: WorkloadSpec | None) -> nn.Module:
    """``core`` with the host steps of ``workload``; ``core`` itself if it has no window op."""
    if workload is None or workload.window is None:
        return core
    return HostWrapped(core, workload)
