import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from perception.object_observation import RGBDObjectDetection, build_object_records
from perception.rgbd_geometry import (
    RGBDGeometryConfig,
    estimate_object_geometry,
    make_transform,
    transform_points,
)


INTRINSICS = {"fx": 100.0, "fy": 100.0, "cx": 2.0, "cy": 2.0}


def test_transform_points_uses_metric_extrinsic():
    points = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    # Identity rotation, camera origin one metre along robot-base x.
    transform = make_transform(np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]))
    assert np.allclose(transform_points(points, transform), [[1.0, 0.0, 1.0]])


def test_estimate_object_geometry_filters_invalid_depth_and_reports_quality():
    depth = np.full((5, 5), 1.0, dtype=np.float32)
    mask = np.ones((5, 5), dtype=np.uint8)
    depth[0, 0] = np.nan
    depth[0, 1] = 0.0
    depth[4, 4] = 4.0  # isolated depth outlier

    geometry = estimate_object_geometry(depth, mask, INTRINSICS)
    assert geometry.point_cloud.shape[0] >= 22
    assert np.allclose(geometry.center_3d[2], 1.0, atol=1e-6)
    assert np.isclose(geometry.depth_valid_ratio, 23 / 25)
    assert 0.0 < geometry.geometry_confidence <= 1.0
    assert geometry.coordinate_frame == "camera_optical"


def test_object_adapter_rejects_masks_without_reliable_depth():
    depth = np.ones((5, 5), dtype=np.float32)
    good_mask = np.ones((5, 5), dtype=np.uint8)
    bad_mask = np.zeros((5, 5), dtype=np.uint8)
    bad_mask[0, 0] = 1
    detections = [
        RGBDObjectDetection("good", 1, good_mask, visibility=0.8),
        RGBDObjectDetection("bad", 2, bad_mask),
    ]

    records, rejected = build_object_records(
        depth,
        detections,
        INTRINSICS,
        np.eye(4),
        config=RGBDGeometryConfig(min_points=5),
    )
    assert [record.object_id for record in records] == ["good"]
    assert records[0].coordinate_frame == "robot_base"
    assert records[0].point_cloud is not None
    assert records[0].visibility == 0.8
    assert "bad" in rejected
