"""Load multiframe echocardiogram DICOM cines as grayscale frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.pixels import convert_color_space


@dataclass
class EchoCine:
    """Decoded grayscale cine plus DICOM metadata used by the tracker."""

    frames: np.ndarray
    fps: float
    sop_instance_uid: str
    path: str
    region_bbox: tuple[int, int, int, int] | None
    photometric: str
    heart_rate: float | None

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def height(self) -> int:
        return int(self.frames.shape[1])

    @property
    def width(self) -> int:
        return int(self.frames.shape[2])


def load_cine(path: str | Path) -> EchoCine:
    """Read a DICOM cine and return uint8 grayscale frames in ``[0, 255]``."""

    path = Path(path)
    ds = pydicom.dcmread(str(path), force=True)
    pixels = np.asarray(ds.pixel_array)
    frames = _to_grayscale_uint8(pixels, ds)
    if frames.ndim != 3:
        raise ValueError(f"Expected a multiframe cine, got array shape {frames.shape}")

    fps = _frame_rate(ds)
    uid = str(getattr(ds, "SOPInstanceUID", path.stem))
    photometric = str(getattr(ds, "PhotometricInterpretation", ""))
    heart_rate = _optional_float(getattr(ds, "HeartRate", None))
    return EchoCine(
        frames=frames,
        fps=fps,
        sop_instance_uid=uid,
        path=str(path),
        region_bbox=_ultrasound_region(ds),
        photometric=photometric,
        heart_rate=heart_rate,
    )


def _to_grayscale_uint8(pixels: np.ndarray, ds: pydicom.Dataset) -> np.ndarray:
    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    samples = int(getattr(ds, "SamplesPerPixel", 1) or 1)

    if pixels.ndim == 2:
        gray = pixels[None, ...]
    elif pixels.ndim == 3 and samples == 1:
        gray = pixels
    elif pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
        gray = _rgb_to_gray(_as_rgb(pixels, photometric))[None, ...]
    elif pixels.ndim == 4:
        rgb = _as_rgb(pixels, photometric)
        gray = _rgb_to_gray(rgb)
    else:
        raise ValueError(f"Unsupported pixel array shape {pixels.shape}")

    gray = np.asarray(gray)
    if gray.dtype != np.uint8:
        gray = _scale_to_uint8(gray)
    return np.ascontiguousarray(gray)


def _as_rgb(pixels: np.ndarray, photometric: str) -> np.ndarray:
    if photometric.startswith("YBR"):
        return convert_color_space(pixels, photometric, "RGB")
    if pixels.shape[-1] == 4:
        return pixels[..., :3]
    return pixels


def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    rgb_f = rgb.astype(np.float32)
    gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def _scale_to_uint8(array: np.ndarray) -> np.ndarray:
    data = array.astype(np.float32)
    lo = float(np.min(data))
    hi = float(np.max(data))
    if hi <= lo:
        return np.zeros(data.shape, dtype=np.uint8)
    scaled = (data - lo) * (255.0 / (hi - lo))
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def _frame_rate(ds: pydicom.Dataset) -> float:
    for name in ("RecommendedDisplayFrameRate", "CineRate"):
        value = _optional_float(getattr(ds, name, None))
        if value and value > 0:
            return value
    frame_time = _optional_float(getattr(ds, "FrameTime", None))
    if frame_time and frame_time > 0:
        return 1000.0 / frame_time
    return 30.0


def _ultrasound_region(ds: pydicom.Dataset) -> tuple[int, int, int, int] | None:
    regions = getattr(ds, "SequenceOfUltrasoundRegions", None)
    if not regions:
        return None
    region = regions[0]
    try:
        x0 = int(region.RegionLocationMinX0)
        y0 = int(region.RegionLocationMinY0)
        x1 = int(region.RegionLocationMaxX1)
        y1 = int(region.RegionLocationMaxY1)
    except Exception:
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _optional_float(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
