from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

TransformMode = Literal["projective", "affine", "similarity"]
WeightMode = Literal["least_squares", "huber", "tukey"]


@dataclass(frozen=True)
class CalibrationResult:
    matrix: np.ndarray
    mode: TransformMode
    weight: WeightMode
    iterations: int
    mean_pixel_error: float
    max_pixel_error: float
    mean_tangential_pixel_error: float
    status: str
    inlier_mask: np.ndarray

    def to_dict(self) -> dict:
        return {
            "matrix": self.matrix.tolist(),
            "mode": self.mode,
            "weight": self.weight,
            "iterations": self.iterations,
            "mean_pixel_error": self.mean_pixel_error,
            "max_pixel_error": self.max_pixel_error,
            "mean_tangential_pixel_error": self.mean_tangential_pixel_error,
            "status": self.status,
            "inlier_mask": self.inlier_mask.tolist(),
        }


def _design_matrix(source: np.ndarray, target: np.ndarray, mode: TransformMode):
    count = len(source)
    if mode == "projective":
        matrix = np.zeros((count * 2, 8), dtype=np.float64)
        values = target.reshape(-1)
        for i, ((x, y), (u, v)) in enumerate(zip(source, target)):
            matrix[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
            matrix[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        return matrix, values
    if mode == "affine":
        matrix = np.zeros((count * 2, 6), dtype=np.float64)
        values = target.reshape(-1)
        for i, (x, y) in enumerate(source):
            matrix[2 * i] = [x, y, 1, 0, 0, 0]
            matrix[2 * i + 1] = [0, 0, 0, x, y, 1]
        return matrix, values
    if mode == "similarity":
        matrix = np.zeros((count * 2, 4), dtype=np.float64)
        values = target.reshape(-1)
        for i, (x, y) in enumerate(source):
            matrix[2 * i] = [x, -y, 1, 0]
            matrix[2 * i + 1] = [y, x, 0, 1]
        return matrix, values
    raise ValueError(f"unknown transform mode: {mode}")


def _parameters_to_matrix(parameters: np.ndarray, mode: TransformMode) -> np.ndarray:
    if mode == "projective":
        return np.array(
            [
                parameters[0:3],
                parameters[3:6],
                [parameters[6], parameters[7], 1.0],
            ],
            dtype=np.float64,
        )
    if mode == "affine":
        return np.array(
            [parameters[0:3], parameters[3:6], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    a, b, tx, ty = parameters
    return np.array([[a, -b, tx], [b, a, ty], [0.0, 0.0, 1.0]])


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((points, np.ones(len(points))))
    mapped = homogeneous @ matrix.T
    if np.any(np.isclose(mapped[:, 2], 0.0)):
        raise ValueError("transform maps a point to infinity")
    return mapped[:, :2] / mapped[:, 2, None]


def _robust_weights(residuals: np.ndarray, mode: WeightMode) -> np.ndarray:
    if mode == "least_squares":
        return np.ones_like(residuals)
    median = np.median(residuals)
    scale = np.median(np.abs(residuals - median)) / 0.6745
    scale = max(float(scale), 1e-9)
    if mode == "huber":
        cutoff = 1.345 * scale
        return np.where(residuals <= cutoff, 1.0, cutoff / residuals)
    if mode == "tukey":
        ratio = residuals / (4.685 * scale)
        return np.where(ratio < 1.0, (1.0 - ratio**2) ** 2, 0.0)
    raise ValueError(f"unknown weight mode: {mode}")


def _fit_matrix(
    source: np.ndarray,
    target: np.ndarray,
    mode: TransformMode,
    weight_mode: WeightMode,
    max_iterations: int,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    design, values = _design_matrix(source, target, mode)
    point_weights = np.ones(len(source), dtype=np.float64)
    matrix = np.eye(3)
    for iteration in range(1, max_iterations + 1):
        row_weights = np.repeat(np.sqrt(point_weights), 2)
        parameters, _, rank, _ = np.linalg.lstsq(
            design * row_weights[:, None],
            values * row_weights,
            rcond=None,
        )
        required_rank = design.shape[1]
        if rank < required_rank:
            raise ValueError("point configuration is degenerate")
        matrix = _parameters_to_matrix(parameters, mode)
        residuals = np.linalg.norm(transform_points(matrix, source) - target, axis=1)
        updated = _robust_weights(residuals, weight_mode)
        if np.max(np.abs(updated - point_weights)) < tolerance:
            point_weights = updated
            break
        point_weights = updated
    return matrix, point_weights, iteration


def fit_calibration(
    pixel_points: np.ndarray,
    physical_points: np.ndarray,
    mode: TransformMode = "projective",
    weight: WeightMode = "huber",
    error_threshold_px: float = 1.0,
    max_iterations: int = 30,
    tolerance: float = 1e-6,
) -> CalibrationResult:
    pixels = np.asarray(pixel_points, dtype=np.float64)
    physical = np.asarray(physical_points, dtype=np.float64)
    if pixels.shape != physical.shape or pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("pixel_points and physical_points must both have shape (N, 2)")
    minimum = {"projective": 4, "affine": 3, "similarity": 2}[mode]
    if len(pixels) < minimum:
        raise ValueError(f"{mode} calibration requires at least {minimum} points")
    if not np.isfinite(pixels).all() or not np.isfinite(physical).all():
        raise ValueError("calibration points must be finite")

    matrix, robust_weights, iterations = _fit_matrix(
        pixels, physical, mode, weight, max_iterations, tolerance
    )
    inverse, _, _ = _fit_matrix(
        physical, pixels, mode, weight, max_iterations, tolerance
    )
    projected_pixels = transform_points(inverse, physical)
    vectors = projected_pixels - pixels
    errors = np.linalg.norm(vectors, axis=1)

    centre = pixels.mean(axis=0)
    radial = pixels - centre
    radial_norm = np.linalg.norm(radial, axis=1)
    tangents = np.column_stack((-radial[:, 1], radial[:, 0]))
    valid = radial_norm > 1e-9
    tangential = np.zeros(len(pixels))
    tangential[valid] = np.abs(
        np.sum(vectors[valid] * tangents[valid], axis=1) / radial_norm[valid]
    )
    return CalibrationResult(
        matrix=matrix,
        mode=mode,
        weight=weight,
        iterations=iterations,
        mean_pixel_error=float(np.mean(errors)),
        max_pixel_error=float(np.max(errors)),
        mean_tangential_pixel_error=float(np.mean(tangential)),
        status="normal" if np.mean(errors) <= error_threshold_px else "abnormal",
        inlier_mask=robust_weights > 0.1,
    )

