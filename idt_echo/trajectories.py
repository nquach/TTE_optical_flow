"""Multiscale dense sampling, tracking, and trajectory pruning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from idt_echo.config import FLAG_KEPT, FLAG_REJECTED, IDTConfig
from idt_echo.flow import median_flow


@dataclass
class _LiveTrack:
    points: list[tuple[float, float]]
    scale: float = 1.0
    start_frame: int = 0


def build_scale_pyramid(height: int, width: int, config: IDTConfig) -> tuple[list[float], list[tuple[int, int]]]:
    min_size = float(min(height, width))
    nlayers = 0
    while min_size >= config.patch_size:
        min_size /= config.scale_stride
        nlayers += 1
    nlayers = max(nlayers, 1)
    scale_num = min(config.scale_num, nlayers)

    scales = [1.0]
    sizes = [(height, width)]
    for i in range(1, scale_num):
        scales.append(scales[i - 1] * config.scale_stride)
        sizes.append((int(round(height / scales[i])), int(round(width / scales[i]))))
    return scales, sizes


def min_eigen_image(gray: torch.Tensor) -> torch.Tensor:
    """Shi-Tomasi min eigenvalue, analogous to ``cv2.cornerMinEigenVal``."""

    if gray.ndim == 2:
        gray = gray[None, None]
    elif gray.ndim == 3:
        gray = gray[:, None]
    gray = gray.to(dtype=torch.float32)
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=torch.float32,
    ).view(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-1, -2)
    ix = F.conv2d(gray, sobel_x, padding=1)
    iy = F.conv2d(gray, sobel_y, padding=1)
    box = torch.ones((1, 1, 3, 3), device=gray.device, dtype=torch.float32)
    a = F.conv2d(ix * ix, box, padding=1)
    b = F.conv2d(ix * iy, box, padding=1)
    c = F.conv2d(iy * iy, box, padding=1)
    disc = torch.sqrt(torch.clamp((a - c) * (a - c) + 4.0 * b * b, min=0.0))
    return 0.5 * (a + c - disc)[0, 0]


def dense_sample(
    gray: torch.Tensor,
    occupied: list[tuple[float, float]],
    config: IDTConfig,
) -> list[tuple[float, float]]:
    """Sample new points on a stride grid, skipping occupied cells and weak texture."""

    height, width = gray.shape
    stride = config.min_distance
    grid_h = height // stride
    grid_w = width // stride
    if grid_h == 0 or grid_w == 0:
        return []

    eig = min_eigen_image(gray)
    max_val = float(eig.max().item()) if eig.numel() else 0.0
    threshold = max_val * config.quality

    counters = np.zeros((grid_h, grid_w), dtype=np.int32)
    x_max = stride * grid_w
    y_max = stride * grid_h
    for x, y in occupied:
        xi = int(np.floor(x))
        yi = int(np.floor(y))
        if xi >= x_max or yi >= y_max or xi < 0 or yi < 0:
            continue
        counters[yi // stride, xi // stride] += 1

    offset = stride // 2
    points: list[tuple[float, float]] = []
    eig_cpu = eig.detach().cpu().numpy()
    for i in range(grid_h):
        for j in range(grid_w):
            if counters[i, j] > 0:
                continue
            x = j * stride + offset
            y = i * stride + offset
            if y >= height or x >= width:
                continue
            if eig_cpu[y, x] > threshold:
                points.append((float(x), float(y)))
    return points


def resize_frame(frame: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if tuple(frame.shape[-2:]) == size:
        return frame
    image = frame[None, None].to(dtype=torch.float32)
    resized = F.interpolate(image, size=size, mode="bilinear", align_corners=False)
    return resized[0, 0]


def resize_flow(flow: torch.Tensor, size: tuple[int, int], scale: float) -> torch.Tensor:
    if tuple(flow.shape[-2:]) == size:
        return flow
    resized = F.interpolate(flow[None], size=size, mode="bilinear", align_corners=False)[0]
    return resized / float(scale)


def sample_flow(flow: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Bilinear sample ``(2, H, W)`` flow at ``(N, 2)`` xy points."""

    if points.numel() == 0:
        return points.new_zeros((0, 2))
    _, height, width = flow.shape
    grid_x = 2.0 * points[:, 0] / max(width - 1, 1) - 1.0
    grid_y = 2.0 * points[:, 1] / max(height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).view(1, 1, -1, 2)
    sampled = F.grid_sample(
        flow[None],
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return sampled[0, :, 0, :].transpose(0, 1)


class DenseTracker:
    """Track densely sampled points independently at each spatial scale."""

    def __init__(self, config: IDTConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.scales: list[float] = []
        self.sizes: list[tuple[int, int]] = []
        self.live: list[list[_LiveTrack]] = []
        self.finished: list[dict] = []
        self.init_counter = 0
        self.frame_index = 0

    def start(self, gray: torch.Tensor) -> None:
        height, width = gray.shape
        self.scales, self.sizes = build_scale_pyramid(height, width, self.config)
        self.live = []
        for scale, size in zip(self.scales, self.sizes):
            gray_s = resize_frame(gray, size)
            points = dense_sample(gray_s, [], self.config)
            tracks = [
                _LiveTrack(points=[pt], scale=scale, start_frame=self.frame_index)
                for pt in points
            ]
            self.live.append(tracks)

    def step(
        self,
        gray: torch.Tensor,
        flow: torch.Tensor,
        frame_index: int,
    ) -> None:
        self.frame_index = frame_index
        self.init_counter += 1
        flow_med = median_flow(flow)

        for i_scale, (scale, size) in enumerate(zip(self.scales, self.sizes)):
            gray_s = resize_frame(gray, size)
            flow_s = resize_flow(flow_med, size, scale)
            kept: list[_LiveTrack] = []
            tracks = self.live[i_scale]
            if tracks:
                prev = torch.tensor(
                    [track.points[-1] for track in tracks],
                    device=self.device,
                    dtype=torch.float32,
                )
                delta = sample_flow(flow_s, prev)
                nxt = prev + delta
                height, width = size
                for track, point in zip(tracks, nxt.tolist()):
                    x, y = float(point[0]), float(point[1])
                    if x <= 0 or x >= width - 1 or y <= 0 or y >= height - 1:
                        continue
                    track.points.append((x, y))
                    if len(track.points) >= self.config.track_length + 1:
                        self._finish(track)
                    else:
                        kept.append(track)
            self.live[i_scale] = kept

            if self.init_counter != self.config.init_gap:
                continue
            occupied = [track.points[-1] for track in self.live[i_scale]]
            new_points = dense_sample(gray_s, occupied, self.config)
            for point in new_points:
                self.live[i_scale].append(
                    _LiveTrack(points=[point], scale=scale, start_frame=frame_index)
                )

        if self.init_counter == self.config.init_gap:
            self.init_counter = 0

    def _finish(self, track: _LiveTrack) -> None:
        xy = np.asarray(track.points, dtype=np.float32) * float(track.scale)
        flag = classify_trajectory(xy, self.config)
        self.finished.append(
            {
                "xy": xy,
                "start_frame": int(track.start_frame),
                "scale": float(track.scale),
                "flag": int(flag),
            }
        )


def classify_trajectory(xy: np.ndarray, config: IDTConfig) -> int:
    if not _is_valid(xy, config):
        return FLAG_REJECTED
    return FLAG_KEPT


def _is_valid(xy: np.ndarray, config: IDTConfig) -> bool:
    if xy.shape[0] < 2:
        return False
    std = xy.std(axis=0)
    if std[0] < config.min_var and std[1] < config.min_var:
        return False
    if std[0] > config.max_var or std[1] > config.max_var:
        return False
    deltas = np.diff(xy, axis=0)
    mags = np.linalg.norm(deltas, axis=1)
    length = float(mags.sum())
    cur_max = float(mags.max()) if mags.size else 0.0
    if cur_max > config.max_dis and cur_max > length * 0.7:
        return False
    return True
