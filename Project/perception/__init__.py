"""RGB-D perception utilities shared by simulation and real-camera adapters."""

from perception.rgbd_geometry import (
    CameraIntrinsics,
    ObjectGeometry,
    RGBDGeometryConfig,
    estimate_object_geometry,
    make_transform,
    transform_points,
)

__all__ = [
    "CameraIntrinsics",
    "ObjectGeometry",
    "RGBDGeometryConfig",
    "estimate_object_geometry",
    "make_transform",
    "transform_points",
]
