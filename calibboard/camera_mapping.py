"""Planar mapping between cameras observing different parts of one coded board."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from .calibration import transform_points
from .decoder import (
    CoordinatePair,
    decode_image,
    marker_correspondences,
    ring_marker_correspondences,
)
from .generator import BoardConfig, ring_anchor_positions
from .simulator import CameraModel


@dataclass(frozen=True)
class CameraMapping:
    a_to_b: np.ndarray
    a_to_board: np.ndarray
    board_to_b: np.ndarray
    inliers_a: int
    inliers_b: int
    mean_error_a_px: float
    mean_error_b_px: float
    camera_a: Optional[CameraModel] = None
    camera_b: Optional[CameraModel] = None

    def map_pixels(self, points: np.ndarray) -> np.ndarray:
        """Map distorted A pixels to distorted B pixels on the board plane."""
        source = np.asarray(points, dtype=np.float64)
        if source.ndim != 2 or source.shape[1] != 2:
            raise ValueError("points must have shape (N, 2)")
        if self.camera_a is not None:
            source = _undistort(source, self.camera_a)
        mapped = transform_points(self.a_to_b, source)
        if self.camera_b is not None:
            normalized = cv2.undistortPoints(
                mapped.reshape(-1, 1, 2),
                self.camera_b.matrix,
                None,
            ).reshape(-1, 2)
            objects = np.column_stack((normalized, np.ones(len(normalized))))
            projected, _ = cv2.projectPoints(
                objects, np.zeros(3), np.zeros(3),
                self.camera_b.matrix, self.camera_b.distortion,
            )
            mapped = projected.reshape(-1, 2)
        return mapped

    def to_dict(self) -> dict:
        return {
            "a_to_b": self.a_to_b.tolist(),
            "a_to_board": self.a_to_board.tolist(),
            "board_to_b": self.board_to_b.tolist(),
            "matrix_pixel_space": (
                "undistorted" if self.camera_a is not None else "raw"
            ),
            "inliers_a": self.inliers_a,
            "inliers_b": self.inliers_b,
            "mean_error_a_px": self.mean_error_a_px,
            "mean_error_b_px": self.mean_error_b_px,
            "camera_a": (
                self.camera_a.__dict__ if self.camera_a is not None else None
            ),
            "camera_b": (
                self.camera_b.__dict__ if self.camera_b is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CameraMapping":
        matrices = [
            np.asarray(data[key], dtype=np.float64)
            for key in ("a_to_b", "a_to_board", "board_to_b")
        ]
        if any(matrix.shape != (3, 3) or not np.isfinite(matrix).all()
               for matrix in matrices):
            raise ValueError("mapping matrices must be finite 3x3 arrays")
        cameras = [
            CameraModel(**data[key]) if data[key] is not None else None
            for key in ("camera_a", "camera_b")
        ]
        if (cameras[0] is None) != (cameras[1] is None):
            raise ValueError("both camera models must be present or absent")
        return cls(
            matrices[0], matrices[1], matrices[2],
            int(data["inliers_a"]), int(data["inliers_b"]),
            float(data["mean_error_a_px"]), float(data["mean_error_b_px"]),
            cameras[0], cameras[1],
        )


def _undistort(points: np.ndarray, camera: CameraModel) -> np.ndarray:
    camera.validate()
    return cv2.undistortPoints(
        points.reshape(-1, 1, 2),
        camera.matrix,
        camera.distortion,
        P=camera.matrix,
    ).reshape(-1, 2)


def _fit_board_homography(
    pairs: Sequence[CoordinatePair],
    camera: Optional[CameraModel],
    threshold_px: float,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    if len(pairs) < 4:
        raise ValueError("each camera needs at least four decoded, non-collinear points")
    board = np.asarray([pair.physical_xy for pair in pairs], dtype=np.float64)
    pixels = np.asarray([pair.image_xy for pair in pairs], dtype=np.float64)
    if not np.isfinite(board).all() or not np.isfinite(pixels).all():
        raise ValueError("calibration points must be finite")
    if len(np.unique(board, axis=0)) != len(board):
        raise ValueError("duplicate board points in camera observations")
    if camera is not None:
        pixels = _undistort(pixels, camera)
    if np.linalg.matrix_rank(board - board.mean(axis=0)) < 2:
        raise ValueError("camera observations must cover a two-dimensional area")
    homography, mask = cv2.findHomography(
        board.astype(np.float64), pixels.astype(np.float64),
        cv2.RANSAC, threshold_px,
    )
    if homography is None or mask is None or int(mask.sum()) < 4:
        raise ValueError("could not establish a consistent planar mapping")
    keep = mask.ravel().astype(bool)
    if np.linalg.matrix_rank(board[keep] - board[keep].mean(axis=0)) < 2:
        raise ValueError("inlier board points are collinear")
    homography, _ = cv2.findHomography(board[keep], pixels[keep], 0)
    if homography is None or abs(np.linalg.det(homography)) < 1e-12:
        raise ValueError("camera mapping is singular")
    error = np.linalg.norm(
        transform_points(homography, board[keep]) - pixels[keep], axis=1
    )
    return homography, np.linalg.inv(homography), int(keep.sum()), float(error.mean())


def fit_camera_mapping(
    pairs_a: Sequence[CoordinatePair],
    pairs_b: Sequence[CoordinatePair],
    camera_a: Optional[CameraModel] = None,
    camera_b: Optional[CameraModel] = None,
    threshold_px: float = 2.0,
) -> CameraMapping:
    """Fit A->B on a fixed plane, without requiring shared visible markers."""
    if (camera_a is None) != (camera_b is None):
        raise ValueError("provide distortion models for both cameras or neither")
    if not np.isfinite(threshold_px) or threshold_px <= 0:
        raise ValueError("threshold_px must be positive and finite")
    shared = {
        (pair.row, pair.col): pair.physical_xy for pair in pairs_a
    }
    for pair in pairs_b:
        key = (pair.row, pair.col)
        if key in shared and not np.allclose(
            shared[key], pair.physical_xy, rtol=0, atol=1e-6
        ):
            raise ValueError("cameras disagree on physical coordinates of shared IDs")
    board_to_a, a_to_board, inliers_a, error_a = _fit_board_homography(
        pairs_a, camera_a, threshold_px
    )
    board_to_b, _, inliers_b, error_b = _fit_board_homography(
        pairs_b, camera_b, threshold_px
    )
    combined = board_to_b @ a_to_board
    combined /= combined[2, 2]
    return CameraMapping(
        combined, a_to_board, board_to_b,
        inliers_a, inliers_b, error_a, error_b, camera_a, camera_b,
    )


def decode_board_view(image: np.ndarray, config: BoardConfig) -> list[CoordinatePair]:
    """Decode a partial image against the same known board configuration."""
    config.validate()
    ring = config.marker_style in ("ring_target", "ring_anchor")
    markers = decode_image(
        image,
        ring_rows=config.rows if ring else None,
        ring_cols=config.cols if ring else None,
        ring_spacing_mm=config.spacing_mm if ring else None,
        ring_anchor_positions=(
            ring_anchor_positions(config.rows, config.cols)
            if config.marker_style == "ring_anchor" else ()
        ),
    )
    markers = [
        marker for marker in markers
        if (marker.payload.row, marker.payload.col) in config.marker_positions
        and abs(marker.payload.spacing_mm - config.spacing_mm) < 1e-6
        and marker.center_method.startswith("ring_circle") == ring
    ]
    if ring:
        return ring_marker_correspondences(markers, config.rows, config.cols)
    return marker_correspondences(markers, config.rows, config.cols)


def calibrate_camera_images(
    image_a: np.ndarray,
    image_b: np.ndarray,
    config: BoardConfig,
    camera_a: Optional[CameraModel] = None,
    camera_b: Optional[CameraModel] = None,
) -> CameraMapping:
    return fit_camera_mapping(
        decode_board_view(image_a, config),
        decode_board_view(image_b, config),
        camera_a, camera_b,
    )
