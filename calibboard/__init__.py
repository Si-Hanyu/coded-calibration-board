"""Encoded checkerboard toolkit."""

__version__ = "1.0.0"

from .adaptive import CameraRequirement, plan_adaptive_board
from .calibration import CalibrationResult, fit_calibration
from .camera_mapping import CameraMapping, calibrate_camera_images, fit_camera_mapping
from .codec import MarkerPayload, decode_grid, encode_grid
from .decoder import (
    CoordinatePair,
    DecodedMarker,
    build_correspondences,
    decode_ring_targets,
    decode_image,
    marker_correspondences,
    ring_marker_correspondences,
)
from .generator import BoardConfig, generate_board, ring_anchor_positions
from .simulator import (
    BoardPose,
    CameraModel,
    DecodeEvaluation,
    ImageDegradation,
    count_size_qualified_markers,
    evaluate_decoding,
    render_camera_view,
)

__all__ = [
    "BoardConfig",
    "BoardPose",
    "CameraRequirement",
    "CameraModel",
    "CameraMapping",
    "CalibrationResult",
    "CoordinatePair",
    "DecodedMarker",
    "DecodeEvaluation",
    "ImageDegradation",
    "MarkerPayload",
    "build_correspondences",
    "marker_correspondences",
    "ring_marker_correspondences",
    "count_size_qualified_markers",
    "decode_grid",
    "decode_image",
    "decode_ring_targets",
    "encode_grid",
    "evaluate_decoding",
    "fit_calibration",
    "fit_camera_mapping",
    "calibrate_camera_images",
    "generate_board",
    "ring_anchor_positions",
    "plan_adaptive_board",
    "render_camera_view",
]
