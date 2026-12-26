"""End-to-end dense trajectory extraction from raw DeepFlow."""

from __future__ import annotations

import gc
import time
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
    flow: np.ndarray | torch.Tensor | None = None,
    timing: bool = False,
) -> TrajectorySet:
    """Extract dense trajectories from a DICOM cine or grayscale frames.

    When ``flow`` is provided, it must be pixel displacements with shape
    ``(N-1, H, W, 2)`` or ``(N-1, 2, H, W)``. DeepFlow is skipped and those
    fields are tracked one frame at a time.

    When ``timing`` is true, the returned set stores ``flow_seconds`` for
    DeepFlow setup and ``calc_batch``, and ``traj_seconds`` for tracker
    start, each ``tracker.step``, and packing. CUDA and MPS are synchronized
    before those timers stop.
    """

    config = config or IDTConfig()
    torch_device = resolve_device(device)
    cine = _as_cine(source)
    start = max(int(config.start_frame), 0)
    end = cine.n_frames - 1 if config.end_frame is None else min(int(config.end_frame), cine.n_frames - 1)
    if end <= start:
        raise ValueError("Need at least two frames to extract trajectories")

    frames = cine.frames[start : end + 1]
    n_pairs = frames.shape[0] - 1
    saved_flow = None if flow is None else _as_saved_flow(flow, n_pairs, frames.shape[1], frames.shape[2])
    batch = int(flow_batch)
    if saved_flow is None and batch < 1:
        raise ValueError(f"flow_batch must be >= 1, got {flow_batch}")

    tracker = DenseTracker(config, torch_device)
    flow_raw_list: list[np.ndarray] = []
    flow_seconds = 0.0
    traj_seconds = 0.0

    clip = torch.as_tensor(np.ascontiguousarray(frames), device=torch_device)
    if clip.ndim == 3:
        clip = clip.unsqueeze(1)
    traj_mark = _timing_mark(torch_device, timing)
    tracker.start(clip[0, 0].to(dtype=torch.float32))
    traj_seconds += _timing_elapsed(torch_device, traj_mark)

    progress_bar = tqdm(total=n_pairs, disable=not progress)
    try:
        if saved_flow is not None:
            for pair_index in range(n_pairs):
                curr_t = clip[pair_index + 1, 0].to(dtype=torch.float32)
                raw_flow_t = _flow_field_tensor(saved_flow[pair_index], torch_device)
                traj_mark = _timing_mark(torch_device, timing)
                tracker.step(curr_t, raw_flow_t, frame_index=pair_index + 1)
                traj_seconds += _timing_elapsed(torch_device, traj_mark)
                if config.keep_flow:
                    flow_raw_list.append(flow_to_numpy(raw_flow_t).astype(np.float32))
                progress_bar.update(1)
        else:
            flow_mark = _timing_mark(torch_device, timing)
            estimator = FlowEstimator(torch_device, compile=compile_flow)
            flow_seconds += _timing_elapsed(torch_device, flow_mark)
            # CUDA graphs and TorchTPU executables are recorded per input shape. Padding the
            # last batch to the full size reuses that recording; pairs are solved independently.
            pad_last = torch_device.type in ("cuda", "tpu")
            pair_start = 0
            while pair_start < n_pairs:
                this = min(batch, n_pairs - pair_start)
                left = clip[pair_start : pair_start + this]
                right = clip[pair_start + 1 : pair_start + 1 + this]
                if pad_last and this < batch:
                    extra = batch - this
                    left = torch.cat([left, left[-1:].expand(extra, -1, -1, -1)])
                    right = torch.cat([right, right[-1:].expand(extra, -1, -1, -1)])
                flow_mark = _timing_mark(torch_device, timing)
                try:
                    flow_fields = estimator.calc_batch(left, right)[:this]
                except Exception as exc:
                    flow_seconds += _timing_elapsed(torch_device, flow_mark)
                    if _is_oom(exc) and this > 1:
                        batch = max(1, this // 2)
                        _empty_cache(torch_device)
                        if progress:
                            print(f"DeepFlow batch reduced to {batch} after running out of memory", flush=True)
                        continue
                    raise
                flow_seconds += _timing_elapsed(torch_device, flow_mark)

                for offset in range(this):
                    pair_index = pair_start + offset
                    curr_t = clip[pair_index + 1, 0].to(dtype=torch.float32)
                    raw_flow_t = flow_fields[offset]
                    traj_mark = _timing_mark(torch_device, timing)
                    tracker.step(curr_t, raw_flow_t, frame_index=pair_index + 1)
                    traj_seconds += _timing_elapsed(torch_device, traj_mark)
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
    traj_mark = _timing_mark(torch_device, timing)
    flow_raw = np.stack(flow_raw_list, axis=0) if flow_raw_list else None
    tracks = pack_trajectories(
        tracker.finished,
        attrs,
        flow_raw=flow_raw,
    )
    traj_seconds += _timing_elapsed(torch_device, traj_mark)
    if timing:
        tracks.flow_seconds = float(flow_seconds)
        tracks.traj_seconds = float(traj_seconds)
    return tracks


def _as_saved_flow(
    flow: np.ndarray | torch.Tensor,
    n_pairs: int,
    height: int,
    width: int,
) -> np.ndarray:
    if isinstance(flow, torch.Tensor):
        array = flow.detach().cpu().numpy()
    else:
        array = np.asarray(flow)
    array = np.ascontiguousarray(array, dtype=np.float32)
    if array.ndim != 4:
        raise ValueError(
            f"flow must have shape (T, H, W, 2) or (T, 2, H, W), got {array.shape}"
        )
    if array.shape[0] != n_pairs:
        raise ValueError(f"flow must contain {n_pairs} fields, got {array.shape[0]}")
    if array.shape[-1] == 2:
        if array.shape[1] != height or array.shape[2] != width:
            raise ValueError(
                f"flow spatial shape {array.shape[1:3]} does not match frames {(height, width)}"
            )
        return array
    if array.shape[1] == 2:
        if array.shape[2] != height or array.shape[3] != width:
            raise ValueError(
                f"flow spatial shape {array.shape[2:]} does not match frames {(height, width)}"
            )
        return np.transpose(array, (0, 2, 3, 1))
    raise ValueError(
        f"flow must have shape (T, H, W, 2) or (T, 2, H, W), got {array.shape}"
    )


def _flow_field_tensor(field: np.ndarray, device: torch.device) -> torch.Tensor:
    chw = np.ascontiguousarray(np.transpose(field, (2, 0, 1)))
    return torch.as_tensor(chw, device=device, dtype=torch.float32)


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


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _timing_mark(device: torch.device, timing: bool) -> float | None:
    if not timing:
        return None
    _synchronize(device)
    return time.perf_counter()


def _timing_elapsed(device: torch.device, started: float | None) -> float:
    if started is None:
        return 0.0
    _synchronize(device)
    return time.perf_counter() - started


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
