"""Probe-motion estimation and frame warping for improved trajectories."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from idt_echo.config import IDTConfig
from idt_echo.flow import FlowEstimator


def estimate_homography(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    flow: np.ndarray,
    config: IDTConfig,
    prev_sift: tuple[list, np.ndarray | None] | None = None,
    curr_sift: tuple[list, np.ndarray | None] | None = None,
) -> tuple[np.ndarray, int, tuple[list, np.ndarray | None], tuple[list, np.ndarray | None]]:
    """Estimate the prev-to-curr homography from SIFT and DeepFlow matches."""

    if prev_sift is None:
        prev_sift = _detect_sift(prev_gray)
    if curr_sift is None:
        curr_sift = _detect_sift(gray)

    prev_sift_pts, curr_sift_pts = _match_sift(prev_sift, curr_sift, config.sift_window)
    prev_flow_pts, curr_flow_pts = _matches_from_flow(
        prev_gray, flow, config.max_flow_corners
    )

    prev_pts = _stack_points(prev_flow_pts, prev_sift_pts)
    curr_pts = _stack_points(curr_flow_pts, curr_sift_pts)

    homography = np.eye(3, dtype=np.float64)
    inliers = 0
    if prev_pts.shape[0] > config.min_matches:
        estimated, inlier_mask = cv2.findHomography(
            prev_pts,
            curr_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=config.ransac_reproj_threshold,
        )
        if estimated is not None and inlier_mask is not None:
            inliers = int(inlier_mask.sum())
            if inliers > config.min_inliers:
                homography = estimated.astype(np.float64)
    return homography, inliers, prev_sift, curr_sift


def warp_frame(
    frame: np.ndarray,
    homography: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Warp ``frame`` (current) into the previous frame using ``H``.

    ``H`` maps previous coordinates to current coordinates, matching the
    original iDT code: the warped current frame is aligned with the previous
    frame so a second flow pass measures residual tissue motion.
    """

    height, width = frame.shape
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ones = torch.ones_like(xs)
    dest = torch.stack((xs, ys, ones), dim=0).reshape(3, -1)
    H = torch.as_tensor(homography, device=device, dtype=torch.float32)
    src = H @ dest
    src_x = src[0] / src[2].clamp_min(1e-8)
    src_y = src[1] / src[2].clamp_min(1e-8)

    image = torch.as_tensor(frame, device=device, dtype=torch.float32)[None, None]
    grid_x = 2.0 * src_x / max(width - 1, 1) - 1.0
    grid_y = 2.0 * src_y / max(height - 1, 1) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).view(1, height, width, 2)
    warped = torch.nn.functional.grid_sample(
        image,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )
    return warped[0, 0].clamp(0, 255).round().to(torch.uint8).cpu().numpy()


def warped_flow(
    estimator: FlowEstimator,
    prev_gray: np.ndarray,
    gray: np.ndarray,
    homography: np.ndarray,
) -> tuple[np.ndarray, torch.Tensor]:
    warped = warp_frame(gray, homography, estimator.device)
    flow = estimator.calc(prev_gray, warped)
    return warped, flow


def _detect_sift(gray: np.ndarray) -> tuple[list, np.ndarray | None]:
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    return list(keypoints), descriptors


def _match_sift(
    prev_sift: tuple[list, np.ndarray | None],
    curr_sift: tuple[list, np.ndarray | None],
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    prev_kpts, prev_desc = prev_sift
    curr_kpts, curr_desc = curr_sift
    empty = np.zeros((0, 2), dtype=np.float32)
    if prev_desc is None or curr_desc is None or len(prev_kpts) == 0 or len(curr_kpts) == 0:
        return empty, empty

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = matcher.match(curr_desc, prev_desc)
    prev_pts = []
    curr_pts = []
    for match in matches:
        prev_pt = prev_kpts[match.trainIdx].pt
        curr_pt = curr_kpts[match.queryIdx].pt
        if abs(prev_pt[0] - curr_pt[0]) <= window and abs(prev_pt[1] - curr_pt[1]) <= window:
            prev_pts.append(prev_pt)
            curr_pts.append(curr_pt)
    if not prev_pts:
        return empty, empty
    return np.asarray(prev_pts, dtype=np.float32), np.asarray(curr_pts, dtype=np.float32)


def _matches_from_flow(
    prev_gray: np.ndarray,
    flow: np.ndarray,
    max_corners: int,
) -> tuple[np.ndarray, np.ndarray]:
    corners = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=max_corners,
        qualityLevel=0.001,
        minDistance=3,
    )
    empty = np.zeros((0, 2), dtype=np.float32)
    if corners is None:
        return empty, empty
    prev_pts = corners.reshape(-1, 2).astype(np.float32)
    height, width = prev_gray.shape
    curr_pts = np.empty_like(prev_pts)
    for i, (x, y) in enumerate(prev_pts):
        xi = int(np.clip(round(float(x)), 0, width - 1))
        yi = int(np.clip(round(float(y)), 0, height - 1))
        curr_pts[i, 0] = xi + float(flow[yi, xi, 0])
        curr_pts[i, 1] = yi + float(flow[yi, xi, 1])
    return prev_pts, curr_pts


def _stack_points(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    if first.size == 0:
        return second
    if second.size == 0:
        return first
    return np.concatenate([first, second], axis=0)


def flow_to_numpy(flow: torch.Tensor) -> np.ndarray:
    array = flow.detach().cpu().numpy()
    if array.ndim == 3 and array.shape[0] == 2:
        return np.transpose(array, (1, 2, 0))
    return array
