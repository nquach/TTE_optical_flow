"""Select CPU, CUDA, MPS, or TPU for PyTorch work."""

from __future__ import annotations

import warnings

import torch


def tpu_available() -> bool:
    try:
        import torch_tpu  # noqa: F401
    except Exception:
        return False
    try:
        device = torch.device("tpu")
        torch.zeros(1, device=device)
        return True
    except Exception:
        return False


def cuda_available() -> bool:
    return bool(torch.cuda.is_available())


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def resolve_device(device: str | torch.device | None = "auto") -> torch.device:
    """Pick the best available device.

    Preference order for ``auto`` is TPU, CUDA, MPS, then CPU. A requested
    device that is missing falls back to the next available option.
    """

    requested = "auto" if device is None else str(device)
    requested_type = requested.split(":")[0].lower()

    available = {
        "tpu": tpu_available(),
        "cuda": cuda_available(),
        "mps": mps_available(),
        "cpu": True,
    }
    preference = ["tpu", "cuda", "mps", "cpu"]

    if requested_type == "auto":
        for name in preference:
            if available[name]:
                return _make_device(name)
        return torch.device("cpu")

    if requested_type in available and available[requested_type]:
        return _make_device(requested if requested_type != "cpu" else "cpu")

    for name in preference:
        if available[name]:
            warnings.warn(
                f"Device '{requested}' is not available; falling back to {name}.",
                RuntimeWarning,
                stacklevel=2,
            )
            return _make_device(name)
    return torch.device("cpu")


def _make_device(name: str) -> torch.device:
    if name.split(":")[0] == "tpu":
        import torch_tpu  # noqa: F401

        return torch.device(name if ":" in name else "tpu")
    return torch.device(name)


def deepflow_device_arg(device: torch.device) -> str:
    """Device string accepted by ``deepflow.DeepFlow``."""

    if device.type == "tpu":
        return "tpu"
    return str(device)
