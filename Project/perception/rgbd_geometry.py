"""Metric object geometry from an aligned RGB-D observation.

The projection convention is the usual optical camera frame: +x right, +y down,
+z forward.  A caller-provided 4x4 transform converts those points to the chosen
output frame (normally ``robot_base``).  Keeping that transform outside the
neural decoder makes calibration explicit and testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_mapping(cls, value: Mapping[str, float]) -> "CameraIntrinsics":
        intrinsics = cls(**{name: float(value[name]) for name in ("fx", "fy", "cx", "cy")})
        if intrinsics.fx <= 0.0 or intrinsics.fy <= 0.0:
            raise ValueError("camera focal lengths fx/fy must be positive")
        return intrinsics

    def to_dict(self) -> dict[str, float]:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy}


@dataclass(frozen=True)
class RGBDGeometryConfig:
    min_depth_m: float = 0.05
    max_depth_m: float = 5.0
    min_points: int = 5
    depth_outlier_sigma: float = 3.5
    depth_outlier_floor_m: float = 0.01
    extent_percentile: float = 2.5
    confidence_uncertainty_scale_m: float = 0.05


@dataclass
class ObjectGeometry:
    center_3d: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    point_cloud: np.ndarray
    coordinate_frame: str
    depth_valid_ratio: float
    position_uncertainty: float
    geometry_confidence: float


def _as_intrinsics(value: CameraIntrinsics | Mapping[str, float]) -> CameraIntrinsics:
    return value if isinstance(value, CameraIntrinsics) else CameraIntrinsics.from_mapping(value)


def depth_to_point_cloud(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics | Mapping[str, float],
    *,
    min_depth_m: float = 0.05,
    max_depth_m: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Back-project masked depth pixels and return points plus valid-depth ratio."""

    depth = np.asarray(depth, dtype=np.float32)
    mask = np.asarray(mask)
    if depth.ndim != 2 or mask.ndim != 2 or depth.shape != mask.shape:
        raise ValueError(f"depth and mask must have the same [H,W] shape, got {depth.shape}/{mask.shape}")

    selected = mask > 0
    selected_count = int(selected.sum())
    if selected_count == 0:
        return np.empty((0, 3), dtype=np.float32), 0.0

    valid = selected & np.isfinite(depth) & (depth >= min_depth_m) & (depth <= max_depth_m)
    ys, xs = np.nonzero(valid)
    zs = depth[ys, xs]
    valid_ratio = float(zs.size / selected_count)
    if zs.size == 0:
        return np.empty((0, 3), dtype=np.float32), valid_ratio

    k = _as_intrinsics(intrinsics)
    x_cam = (xs.astype(np.float32) - k.cx) * zs / k.fx
    y_cam = (ys.astype(np.float32) - k.cy) * zs / k.fy
    return np.stack([x_cam, y_cam, zs], axis=-1).astype(np.float32), valid_ratio


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a homogeneous transform ``T_output_input`` to an ``[N,3]`` cloud."""

    points = np.asarray(points, dtype=np.float32)
    transform = np.asarray(transform, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape [N,3], got {points.shape}")
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        raise ValueError("transform must be a finite 4x4 matrix")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("transform must be homogeneous with last row [0,0,0,1]")

    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)


def _quaternion_wxyz_to_matrix(quaternion_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(quaternion_wxyz, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError("quaternion_wxyz must have four elements")
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("quaternion must be non-zero")
    w, x, y, z = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_transform(position: np.ndarray, quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Build ``T_parent_child`` from a child pose expressed in its parent frame."""

    position = np.asarray(position, dtype=np.float64)
    if position.shape != (3,):
        raise ValueError("position must have three elements")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _quaternion_wxyz_to_matrix(quaternion_wxyz)
    transform[:3, 3] = position
    return transform


def _filter_depth_outliers(points: np.ndarray, cfg: RGBDGeometryConfig) -> np.ndarray:
    if points.shape[0] < cfg.min_points:
        return points
    depths = points[:, 2]
    median = np.median(depths)
    mad = np.median(np.abs(depths - median))
    robust_sigma = 1.4826 * mad
    threshold = max(cfg.depth_outlier_sigma * robust_sigma, cfg.depth_outlier_floor_m)
    filtered = points[np.abs(depths - median) <= threshold]
    return filtered if filtered.shape[0] >= cfg.min_points else points


def estimate_object_geometry(
    depth: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics | Mapping[str, float],
    *,
    camera_to_output: np.ndarray | None = None,
    output_frame: str = "camera_optical",
    config: RGBDGeometryConfig | None = None,
) -> ObjectGeometry:
    """Estimate robust center, visible extent and confidence for one object mask.

    ``size_xyz`` is the visible point-cloud extent, not a completed CAD-model size.
    A ``ValueError`` indicates that metric geometry is not reliable enough to use.
    """

    cfg = config or RGBDGeometryConfig()
    points_camera, valid_ratio = depth_to_point_cloud(
        depth,
        mask,
        intrinsics,
        min_depth_m=cfg.min_depth_m,
        max_depth_m=cfg.max_depth_m,
    )
    points_camera = _filter_depth_outliers(points_camera, cfg)
    if points_camera.shape[0] < cfg.min_points:
        raise ValueError(
            f"object has only {points_camera.shape[0]} valid depth points; minimum is {cfg.min_points}"
        )

    points = (
        transform_points(points_camera, camera_to_output)
        if camera_to_output is not None
        else points_camera
    )
    center = np.median(points, axis=0)
    low = np.percentile(points, cfg.extent_percentile, axis=0)
    high = np.percentile(points, 100.0 - cfg.extent_percentile, axis=0)
    size = np.maximum(high - low, 0.0)

    distances = np.linalg.norm(points - center, axis=1)
    uncertainty = float(np.median(distances) / np.sqrt(points.shape[0]))
    count_score = min(1.0, points.shape[0] / max(1, cfg.min_points * 4))
    uncertainty_score = float(np.exp(-uncertainty / cfg.confidence_uncertainty_scale_m))
    confidence = float(np.clip(valid_ratio * count_score * uncertainty_score, 0.0, 1.0))

    return ObjectGeometry(
        center_3d=tuple(float(v) for v in center),
        size_xyz=tuple(float(v) for v in size),
        point_cloud=points,
        coordinate_frame=output_frame,
        depth_valid_ratio=valid_ratio,
        position_uncertainty=uncertainty,
        geometry_confidence=confidence,
    )
