"""End-to-end dense trajectory extraction from raw DeepFlow."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from idt_echo._version import __version__
from idt_echo.config import IDTConfig
from idt_echo.device import resolve_device
from idt_echo.dicom import EchoCine, load_cine
from idt_echo.flow import FlowEstimator
from idt_echo.io import TrajectorySet, pack_trajectories
from idt_echo.stabilize import flow_to_numpy
from idt_echo.trajectories import DenseTracker


def extract_trajectories(
    source: str | Path | np.ndarray | EchoCine,
    device: str | torch.device | None = "auto",
    config: IDTConfig | None = None,
    compile_flow: bool = False,
    progress: bool = False,
    flow_batch: int = 4,
) -> TrajectorySet:
    """Extract dense trajectories from a DICOM cine or grayscale frames."""

    config = config or IDTConfig()
    torch_device = resolve_device(device)
    cine = _as_cine(source)
    start = max(int(config.start_frame), 0)
    end = cine.n_frames - 1 if config.end_frame is None else min(int(config.end_frame), cine.n_frames - 1)
    if end <= start:
        raise ValueError("Need at least two frames to extract trajectories")
    batch = int(flow_batch)
    if batch < 1:
        raise ValueError(f"flow_batch must be >= 1, got {flow_batch}")

    frames = cine.frames[start : end + 1]

    estimator = FlowEstimator(torch_device, compile=compile_flow)
    tracker = DenseTracker(config, torch_device)

    n_pairs = frames.shape[0] - 1
    flow_raw_list: list[np.ndarray] = []

    clip = torch.as_tensor(np.ascontiguousarray(frames), device=torch_device)
    if clip.ndim == 3:
        clip = clip.unsqueeze(1)
    tracker.start(clip[0, 0].to(dtype=torch.float32))

    # CUDA graphs and TorchTPU executables are recorded per input shape. Padding the
    # last batch to the full size reuses that recording; pairs are solved independently.
    pad_last = torch_device.type in ("cuda", "tpu")
    pair_start = 0
    progress_bar = tqdm(total=n_pairs, disable=not progress)
    try:
        while pair_start < n_pairs:
            this = min(batch, n_pairs - pair_start)
            left = clip[pair_start : pair_start + this]
            right = clip[pair_start + 1 : pair_start + 1 + this]
            if pad_last and this < batch:
                extra = batch - this
                left = torch.cat([left, left[-1:].expand(extra, -1, -1, -1)])
                right = torch.cat([right, right[-1:].expand(extra, -1, -1, -1)])
            try:
                flow_fields = estimator.calc_batch(left, right)[:this]
            except Exception as exc:
                if _is_oom(exc) and this > 1:
                    batch = max(1, this // 2)
                    _empty_cache(torch_device)
                    if progress:
                        print(f"DeepFlow batch reduced to {batch} after running out of memory", flush=True)
                    continue
                raise

            for offset in range(this):
                pair_index = pair_start + offset
                curr_t = clip[pair_index + 1, 0].to(dtype=torch.float32)
                raw_flow_t = flow_fields[offset]
                tracker.step(curr_t, raw_flow_t, frame_index=pair_index + 1)
                if config.keep_flow:
                    flow_raw_list.append(flow_to_numpy(raw_flow_t).astype(np.float32))
                progress_bar.update(1)
            pair_start += this
    finally:
        progress_bar.close()

    attrs = {
        "source_path": cine.path,
        "sop_instance_uid": cine.sop_instance_uid,
        "fps": float(cine.fps),
        "height": int(cine.height),
        "width": int(cine.width),
        "n_frames": int(frames.shape[0]),
        "start_frame": int(start),
        "end_frame": int(end),
        "device": str(torch_device),
        "package_version": __version__,
        "photometric": cine.photometric,
        "params": str(config.to_dict()),
    }
    flow_raw = np.stack(flow_raw_list, axis=0) if flow_raw_list else None
    return pack_trajectories(
        tracker.finished,
        attrs,
        flow_raw=flow_raw,
    )


def _as_cine(source: str | Path | np.ndarray | EchoCine) -> EchoCine:
    if isinstance(source, EchoCine):
        return source
    if isinstance(source, (str, Path)):
        return load_cine(source)
    frames = np.asarray(source)
    if frames.ndim != 3:
        raise ValueError(f"NumPy cine must have shape (T, H, W), got {frames.shape}")
    if frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)
    return EchoCine(
        frames=np.ascontiguousarray(frames),
        fps=30.0,
        sop_instance_uid="numpy",
        path="",
        region_bbox=None,
        photometric="MONOCHROME2",
        heart_rate=None,
    )


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif device.type == "tpu":
        gc.collect()


def _is_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "out of memory" in message or "resource exhausted" in message
