"""GIF visualization of trajectories and optical flow."""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from idt_echo.config import FLAG_KEPT, FLAG_REJECTED
from idt_echo.device import resolve_device
from idt_echo.dicom import load_cine
from idt_echo.flow import FlowEstimator
from idt_echo.io import TrajectorySet
from idt_echo.stabilize import flow_to_numpy


def visualize_gifs(
    tracks: TrajectorySet,
    cine: str | Path | np.ndarray,
    out_dir: str | Path,
    stride: int = 10,
    fps: float | None = None,
    max_frames: int | None = None,
) -> dict[str, Path]:
    """Write paper-style trajectory and flow GIFs.

    ``stride`` sparsifies tracks for display. The original DenseTrack docs
    recommend 10 pixels or more; the extraction default of 5 is too dense.
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = _load_frames(cine, tracks)
    if max_frames is not None:
        frames = frames[:max_frames]
    display_fps = float(fps or tracks.attrs.get("fps", 15) or 15)
    selected = _select_tracks(tracks, stride)

    tracks_gif = out_dir / "tracks.gif"
    idt_gif = out_dir / "idt_tracks.gif"
    _write_gif(tracks_gif, _classic_frames(frames, tracks, selected), display_fps)
    _write_gif(idt_gif, _idt_frames(frames, tracks, selected), display_fps)

    flow_raw = _ensure_flow(tracks, frames)
    raw_gif = out_dir / "flow_raw.gif"
    _write_gif(
        raw_gif,
        [_flow_overlay(frames[i], flow_raw[i]) for i in range(len(flow_raw))],
        display_fps,
    )
    return {
        "tracks": tracks_gif,
        "idt_tracks": idt_gif,
        "flow_raw": raw_gif,
    }


def _load_frames(cine: str | Path | np.ndarray, tracks: TrajectorySet) -> np.ndarray:
    if isinstance(cine, np.ndarray):
        frames = cine
        if frames.ndim == 4:
            frames = frames[..., 0]
    else:
        frames = load_cine(cine).frames
    start = int(tracks.attrs.get("start_frame", 0) or 0)
    n_frames = int(tracks.attrs.get("n_frames", frames.shape[0]) or frames.shape[0])
    return frames[start : start + n_frames]


def _select_tracks(tracks: TrajectorySet, stride: int) -> list[int]:
    selected = []
    cell = max(int(stride), 1)
    occupied: set[tuple[int, int, int]] = set()
    for i in range(tracks.n_tracks):
        xy = tracks.track_xy(i)
        if xy.size == 0:
            continue
        x0, y0 = xy[0]
        key = (int(tracks.start_frame[i]), int(x0) // cell, int(y0) // cell)
        if key in occupied:
            continue
        occupied.add(key)
        selected.append(i)
    return selected


def _classic_frames(frames: np.ndarray, tracks: TrajectorySet, selected: list[int]) -> list[np.ndarray]:
    colors = _palette(len(selected))
    rendered = []
    for t, gray in enumerate(frames):
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for color, index in zip(colors, selected):
            _draw_track(canvas, tracks, index, t, color=color, draw_point=True)
        rendered.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    return rendered


def _idt_frames(frames: np.ndarray, tracks: TrajectorySet, selected: list[int]) -> list[np.ndarray]:
    rendered = []
    for t, gray in enumerate(frames):
        canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for index in selected:
            flag = int(tracks.flags[index])
            if flag == FLAG_REJECTED:
                _draw_track(canvas, tracks, index, t, color=(255, 255, 255), draw_point=False)
        for index in selected:
            flag = int(tracks.flags[index])
            if flag == FLAG_KEPT:
                _draw_track(canvas, tracks, index, t, color=(0, 255, 0), draw_point=True)
        rendered.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    return rendered


def _draw_track(
    canvas: np.ndarray,
    tracks: TrajectorySet,
    index: int,
    frame_index: int,
    color: tuple[int, int, int],
    draw_point: bool,
) -> None:
    start = int(tracks.start_frame[index])
    xy = tracks.track_xy(index)
    local = frame_index - start
    if local < 0 or local >= xy.shape[0]:
        return
    last = min(local, xy.shape[0] - 1)
    for j in range(last):
        p0 = tuple(np.round(xy[j]).astype(int))
        p1 = tuple(np.round(xy[j + 1]).astype(int))
        cv2.line(canvas, p0, p1, color, 1, cv2.LINE_AA)
    if draw_point:
        pt = tuple(np.round(xy[last]).astype(int))
        cv2.circle(canvas, pt, 2, (0, 0, 255), -1, cv2.LINE_AA)


def _ensure_flow(tracks: TrajectorySet, frames: np.ndarray) -> np.ndarray:
    n_pairs = frames.shape[0] - 1
    if tracks.flow_raw is not None:
        return tracks.flow_raw[:n_pairs]

    device = resolve_device(str(tracks.attrs.get("device", "auto")))
    estimator = FlowEstimator(device)
    raw = []
    for i in range(n_pairs):
        raw.append(flow_to_numpy(estimator.calc(frames[i], frames[i + 1])))
    return np.stack(raw, axis=0)


def flow_to_color(flow: np.ndarray) -> np.ndarray:
    """Middlebury color wheel, flow shape ``(H, W, 2)``."""

    u = flow[..., 0]
    v = flow[..., 1]
    mag = np.sqrt(u * u + v * v)
    ang = np.arctan2(-v, -u) / np.pi
    hue = ((ang + 1.0) / 2.0 * 179.0).astype(np.uint8)
    scale = np.percentile(mag, 99) if np.any(mag) else 1.0
    scale = max(float(scale), 1e-6)
    sat = np.clip(mag / scale, 0, 1)
    hsv = np.zeros((*mag.shape, 3), dtype=np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = (sat * 255).astype(np.uint8)
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def _flow_overlay(gray: np.ndarray, flow: np.ndarray) -> np.ndarray:
    color = flow_to_color(flow)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 0.35, color, 0.65, 0)


def _write_gif(path: Path, frames: list[np.ndarray], fps: float) -> None:
    duration = 1.0 / max(float(fps), 1.0)
    imageio.mimsave(path, frames, duration=duration, loop=0)


def _palette(n: int) -> list[tuple[int, int, int]]:
    colors = []
    for i in range(max(n, 1)):
        hue = int(179 * (i / max(n, 1)))
        hsv = np.uint8([[[hue, 220, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        colors.append((int(bgr[0]), int(bgr[1]), int(bgr[2])))
    return colors
