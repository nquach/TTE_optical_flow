"""In-memory trajectory set and compact HDF5 storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from idt_echo._version import __version__
from idt_echo.config import FLAG_NAMES


@dataclass
class TrajectorySet:
    """Variable-length dense trajectories for one cine."""

    xy: np.ndarray
    offsets: np.ndarray
    start_frame: np.ndarray
    scale: np.ndarray
    flags: np.ndarray
    warp_disp: np.ndarray | None = None
    homography: np.ndarray | None = None
    inliers: np.ndarray | None = None
    attrs: dict = field(default_factory=dict)
    flow_raw: np.ndarray | None = None
    flow_warped: np.ndarray | None = None
    flow_seconds: float | None = None
    traj_seconds: float | None = None

    @property
    def n_tracks(self) -> int:
        return int(self.start_frame.shape[0])

    def track_xy(self, index: int) -> np.ndarray:
        start = int(self.offsets[index])
        end = int(self.offsets[index + 1])
        return self.xy[start:end]

    def track_warp_disp(self, index: int) -> np.ndarray | None:
        if self.warp_disp is None:
            return None
        start = int(self.offsets[index]) - index
        end = int(self.offsets[index + 1]) - (index + 1)
        return self.warp_disp[start:end]

    def save(self, path: str | Path) -> None:
        save_trajectories(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "TrajectorySet":
        return load_trajectories(path)


def pack_trajectories(
    tracks: list[dict],
    attrs: dict,
    homography: np.ndarray | None = None,
    inliers: np.ndarray | None = None,
    flow_raw: np.ndarray | None = None,
    flow_warped: np.ndarray | None = None,
) -> TrajectorySet:
    if tracks:
        lengths = [int(track["xy"].shape[0]) for track in tracks]
        offsets = np.zeros(len(tracks) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        xy = np.concatenate([track["xy"] for track in tracks], axis=0).astype(np.float32)
        start_frame = np.asarray([track["start_frame"] for track in tracks], dtype=np.int32)
        scale = np.asarray([track["scale"] for track in tracks], dtype=np.float32)
        flags = np.asarray([track["flag"] for track in tracks], dtype=np.uint8)
        if all("warp_disp" in track for track in tracks):
            warp_disp = np.concatenate([track["warp_disp"] for track in tracks], axis=0).astype(np.float32)
        else:
            warp_disp = None
    else:
        offsets = np.zeros(1, dtype=np.int64)
        xy = np.zeros((0, 2), dtype=np.float32)
        start_frame = np.zeros((0,), dtype=np.int32)
        scale = np.zeros((0,), dtype=np.float32)
        flags = np.zeros((0,), dtype=np.uint8)
        warp_disp = None

    return TrajectorySet(
        xy=xy,
        offsets=offsets,
        start_frame=start_frame,
        scale=scale,
        flags=flags,
        warp_disp=warp_disp,
        homography=None if homography is None else np.asarray(homography, dtype=np.float32),
        inliers=None if inliers is None else np.asarray(inliers, dtype=np.int32),
        attrs=attrs,
        flow_raw=flow_raw,
        flow_warped=flow_warped,
    )


def save_trajectories(tracks: TrajectorySet, path: str | Path, save_flow: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as handle:
        for key, value in tracks.attrs.items():
            handle.attrs[key] = _attr_value(value)
        handle.attrs["package_version"] = tracks.attrs.get("package_version", __version__)
        handle.attrs["flag_names"] = ",".join(FLAG_NAMES[i] for i in sorted(FLAG_NAMES))
        if tracks.homography is not None:
            handle.create_dataset("homography", data=tracks.homography, compression="gzip")
        if tracks.inliers is not None:
            handle.create_dataset("inliers", data=tracks.inliers, compression="gzip")
        group = handle.create_group("traj")
        group.create_dataset("offsets", data=tracks.offsets, compression="gzip")
        group.create_dataset("xy", data=tracks.xy, compression="gzip")
        group.create_dataset("start_frame", data=tracks.start_frame, compression="gzip")
        group.create_dataset("scale", data=tracks.scale, compression="gzip")
        group.create_dataset("flags", data=tracks.flags, compression="gzip")
        if tracks.warp_disp is not None:
            group.create_dataset("warp_disp", data=tracks.warp_disp, compression="gzip")
        if save_flow and tracks.flow_raw is not None:
            handle.create_dataset("flow_raw", data=tracks.flow_raw, compression="gzip")
        if save_flow and tracks.flow_warped is not None:
            handle.create_dataset("flow_warped", data=tracks.flow_warped, compression="gzip")


def load_trajectories(path: str | Path) -> TrajectorySet:
    path = Path(path)
    with h5py.File(path, "r") as handle:
        attrs = {key: _decode_attr(handle.attrs[key]) for key in handle.attrs}
        group = handle["traj"]
        warp = np.asarray(group["warp_disp"]) if "warp_disp" in group else None
        flow_raw = np.asarray(handle["flow_raw"]) if "flow_raw" in handle else None
        flow_warped = np.asarray(handle["flow_warped"]) if "flow_warped" in handle else None
        homography = np.asarray(handle["homography"]) if "homography" in handle else None
        inliers = np.asarray(handle["inliers"]) if "inliers" in handle else None
        return TrajectorySet(
            xy=np.asarray(group["xy"]),
            offsets=np.asarray(group["offsets"]),
            start_frame=np.asarray(group["start_frame"]),
            scale=np.asarray(group["scale"]),
            flags=np.asarray(group["flags"]),
            warp_disp=warp,
            homography=homography,
            inliers=inliers,
            attrs=attrs,
            flow_raw=flow_raw,
            flow_warped=flow_warped,
        )


def _attr_value(value):
    if isinstance(value, (dict, list, tuple)):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if value is None:
        return ""
    return value


def _decode_attr(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value
