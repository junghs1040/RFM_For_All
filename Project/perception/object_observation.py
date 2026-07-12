"""Adapter from RGB-D instance masks to decoder-ready object records."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from models.object_encoder import ObjectRecord
from perception.rgbd_geometry import (
    CameraIntrinsics,
    RGBDGeometryConfig,
    estimate_object_geometry,
)


@dataclass
class RGBDObjectDetection:
    object_id: str
    category_id: int
    mask: np.ndarray
    visibility: float = 1.0


def build_object_records(
    depth_m: np.ndarray,
    detections: list[RGBDObjectDetection],
    intrinsics: CameraIntrinsics | dict[str, float],
    camera_to_robot_base: np.ndarray,
    *,
    config: RGBDGeometryConfig | None = None,
) -> tuple[list[ObjectRecord], dict[str, str]]:
    """Convert detections into records and report objects rejected for bad depth.

    The caller remains responsible for RGB/depth alignment and hand-eye calibration.
    Rejected detections are omitted instead of silently receiving fake coordinates.
    """

    records: list[ObjectRecord] = []
    rejected: dict[str, str] = {}
    for detection in detections:
        try:
            geometry = estimate_object_geometry(
                depth_m,
                detection.mask,
                intrinsics,
                camera_to_output=camera_to_robot_base,
                output_frame="robot_base",
                config=config,
            )
        except ValueError as exc:
            rejected[detection.object_id] = str(exc)
            continue

        records.append(
            ObjectRecord(
                object_id=detection.object_id,
                category_id=detection.category_id,
                mask=torch.from_numpy((np.asarray(detection.mask) > 0).astype(np.float32)),
                center_3d=geometry.center_3d,
                size_xyz=geometry.size_xyz,
                coordinate_frame=geometry.coordinate_frame,
                position_uncertainty=geometry.position_uncertainty,
                depth_valid_ratio=geometry.depth_valid_ratio,
                visibility=float(np.clip(detection.visibility, 0.0, 1.0)),
                geometry_confidence=geometry.geometry_confidence,
                point_cloud=torch.from_numpy(geometry.point_cloud.copy()),
            )
        )
    return records, rejected
