"""DeepFlow wrapper used for raw optical flow."""

from __future__ import annotations

import numpy as np
import torch
from deepflow import DeepFlow

from idt_echo.device import deepflow_device_arg


class FlowEstimator:
    """Reusable DeepFlow solver. One instance keeps CUDA graphs and TPU compiles."""

    def __init__(
        self,
        device: torch.device,
        compile: bool = False,
        **deepflow_kwargs,
    ) -> None:
        self.device = device
        self.model = DeepFlow(
            device=deepflow_device_arg(device),
            compile=compile,
            **deepflow_kwargs,
        )

    def calc(self, frame0: np.ndarray | torch.Tensor, frame1: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Return flow as a float32 tensor ``(2, H, W)`` on ``self.device``."""

        flow = self.model.calc(frame0, frame1)
        return _as_chw_flow(flow, self.device)

    def calc_batch(self, frames0: torch.Tensor, frames1: torch.Tensor) -> torch.Tensor:
        """Estimate flow for a batch of grayscale pairs.

        Inputs are ``(N, H, W)`` or ``(N, 1, H, W)``. Output is ``(N, 2, H, W)``.
        """

        flow = self.model.calc(frames0, frames1)
        if isinstance(flow, np.ndarray):
            tensor = torch.from_numpy(np.ascontiguousarray(flow)).to(self.device)
        else:
            tensor = flow.to(self.device)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        return tensor.to(dtype=torch.float32)


def _as_chw_flow(flow: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if isinstance(flow, np.ndarray):
        tensor = torch.from_numpy(np.ascontiguousarray(flow))
        if tensor.ndim == 3 and tensor.shape[-1] == 2:
            tensor = tensor.permute(2, 0, 1)
        return tensor.to(device=device, dtype=torch.float32)
    tensor = flow.detach()
    if tensor.ndim == 3 and tensor.shape[-1] == 2:
        tensor = tensor.permute(2, 0, 1)
    if tensor.ndim == 4:
        tensor = tensor[0]
    return tensor.to(device=device, dtype=torch.float32)


def median_flow(flow: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """3x3 median filter on a ``(2, H, W)`` or ``(N, 2, H, W)`` flow field."""

    squeeze = False
    if flow.ndim == 3:
        flow = flow.unsqueeze(0)
        squeeze = True
    pad = kernel // 2
    padded = torch.nn.functional.pad(flow, (pad, pad, pad, pad), mode="replicate")
    patches = padded.unfold(2, kernel, 1).unfold(3, kernel, 1)
    filtered = patches.contiguous().view(*patches.shape[:4], -1).median(dim=-1).values
    return filtered[0] if squeeze else filtered
