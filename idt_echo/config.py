"""Default parameters matching Wang and Schmid improved dense trajectories."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import sqrt


FLAG_KEPT = 0
FLAG_PROBE_MOTION = 1
FLAG_REJECTED = 2

FLAG_NAMES = {
    FLAG_KEPT: "kept",
    FLAG_PROBE_MOTION: "probe_motion",
    FLAG_REJECTED: "rejected",
}


@dataclass
class IDTConfig:
    """Tracking and sampling defaults from the original iDT code."""

    track_length: int = 15
    min_distance: int = 5
    scale_num: int = 8
    scale_stride: float = sqrt(2.0)
    quality: float = 0.001
    init_gap: int = 1
    patch_size: int = 32
    min_var: float = sqrt(3.0)
    max_var: float = 50.0
    max_dis: float = 20.0
    camera_motion_threshold: float = 1.0
    min_matches: int = 50
    min_inliers: int = 25
    ransac_reproj_threshold: float = 1.0
    sift_window: int = 25
    max_flow_corners: int = 1000
    start_frame: int = 0
    end_frame: int | None = None
    keep_flow: bool = False

    def to_dict(self) -> dict:
        return asdict(self)
