from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import cv2
import numpy as np

from .decoder import DecodedMarker
from .generator import BoardConfig

DEFAULT_MINIMUM_MARKER_PIXELS = 64.0


@dataclass(frozen=True)
class CameraModel:
    width: int = 1280
    height: int = 960
    fx: float = 1200.0
    fy: float = 1200.0
    cx: float = 640.0
    cy: float = 480.0
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0

    @property
    def matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def distortion(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3])

    def validate(self) -> None:
        if self.width < 64 or self.height < 64:
            raise ValueError("camera width and height must be at least 64 pixels")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("camera focal lengths must be positive")


@dataclass(frozen=True)
class BoardPose:
    rx_deg: float = 0.0
    ry_deg: float = 0.0
    rz_deg: float = 0.0
    tx_mm: float = 0.0
    ty_mm: float = 0.0
    tz_mm: float = 120.0

    def validate(self) -> None:
        if self.tz_mm <= 0:
            raise ValueError("board distance tz_mm must be positive")


@dataclass(frozen=True)
class ImageDegradation:
    gaussian_noise_sigma: float = 0.0
    gaussian_blur_kernel: int = 0
    motion_blur_length: int = 0
    brightness_gradient: float = 0.0
    jpeg_quality: int = 100
    occlusion_fraction: float = 0.0
    seed: int = 0

    def validate(self) -> None:
        if self.gaussian_noise_sigma < 0:
            raise ValueError("noise sigma must not be negative")
        if self.gaussian_blur_kernel not in (0, 1) and self.gaussian_blur_kernel % 2 == 0:
            raise ValueError("Gaussian blur kernel must be zero or an odd number")
        if self.motion_blur_length < 0:
            raise ValueError("motion blur length must not be negative")
        if not 0.0 <= self.brightness_gradient <= 1.0:
            raise ValueError("brightness gradient must be in [0, 1]")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("JPEG quality must be in [1, 100]")
        if not 0.0 <= self.occlusion_fraction <= 0.5:
            raise ValueError("occlusion fraction must be in [0, 0.5]")


@dataclass(frozen=True)
class SimulationResult:
    image: np.ndarray
    marker_centres: Dict[Tuple[int, int], Tuple[float, float]]
    marker_corners: Dict[Tuple[int, int], np.ndarray]
    checker_corners: np.ndarray
    camera: CameraModel
    pose: BoardPose


@dataclass(frozen=True)
class DecodeEvaluation:
    expected_markers: int
    visible_markers: int
    decodable_markers: int
    detected_markers: int
    correct_markers: int
    false_positives: int
    recall: float
    visible_recall: float
    decodable_recall: float
    precision: float
    mean_centre_error_px: float
    max_centre_error_px: float
    elapsed_seconds: float

    def to_dict(self) -> dict:
        return {
            "expected_markers": self.expected_markers,
            "visible_markers": self.visible_markers,
            "decodable_markers": self.decodable_markers,
            "detected_markers": self.detected_markers,
            "correct_markers": self.correct_markers,
            "false_positives": self.false_positives,
            "recall": self.recall,
            "visible_recall": self.visible_recall,
            "decodable_recall": self.decodable_recall,
            "precision": self.precision,
            "mean_centre_error_px": self.mean_centre_error_px,
            "max_centre_error_px": self.max_centre_error_px,
            "elapsed_seconds": self.elapsed_seconds,
        }


def _rotation_matrix(pose: BoardPose) -> np.ndarray:
    rx, ry, rz = np.deg2rad([pose.rx_deg, pose.ry_deg, pose.rz_deg])
    rotate_x = np.array(
        [[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]]
    )
    rotate_y = np.array(
        [[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]]
    )
    rotate_z = np.array(
        [[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]]
    )
    return rotate_z @ rotate_y @ rotate_x


def _project_board_points(
    xy_points: np.ndarray,
    camera: CameraModel,
    pose: BoardPose,
) -> np.ndarray:
    rotation = _rotation_matrix(pose)
    rotation_vector, _ = cv2.Rodrigues(rotation)
    translation = np.array(
        [pose.tx_mm, pose.ty_mm, pose.tz_mm], dtype=np.float64
    )
    points_3d = np.column_stack((xy_points, np.zeros(len(xy_points))))
    projected, _ = cv2.projectPoints(
        points_3d,
        rotation_vector,
        translation,
        camera.matrix,
        camera.distortion,
    )
    return projected.reshape(-1, 2)


def _camera_remap(
    config: BoardConfig,
    camera: CameraModel,
    pose: BoardPose,
) -> Tuple[np.ndarray, np.ndarray]:
    pixel_x, pixel_y = np.meshgrid(
        np.arange(camera.width, dtype=np.float32),
        np.arange(camera.height, dtype=np.float32),
    )
    distorted_pixels = np.column_stack((pixel_x.ravel(), pixel_y.ravel()))
    rays_xy = cv2.undistortPoints(
        distorted_pixels.reshape(-1, 1, 2),
        camera.matrix,
        camera.distortion,
    ).reshape(-1, 2)
    rays = np.column_stack((rays_xy, np.ones(len(rays_xy))))

    rotation = _rotation_matrix(pose)
    inverse_rotation = rotation.T
    translation = np.array(
        [pose.tx_mm, pose.ty_mm, pose.tz_mm], dtype=np.float64
    )
    translation_board = inverse_rotation @ translation
    rays_board = rays @ inverse_rotation.T
    denominator = rays_board[:, 2]
    scale = np.divide(
        translation_board[2],
        denominator,
        out=np.full_like(denominator, -1.0),
        where=np.abs(denominator) > 1e-9,
    )
    board_points = rays_board * scale[:, None] - translation_board

    pixels_per_mm = config.cell_pixels / config.spacing_mm
    board_cols = (
        config.cols - 1
        if config.marker_style in ("ring_target", "ring_anchor")
        else config.cols
    )
    board_rows = (
        config.rows - 1
        if config.marker_style in ("ring_target", "ring_anchor")
        else config.rows
    )
    map_x = (
        (board_points[:, 0] + board_cols * config.spacing_mm / 2.0)
        * pixels_per_mm
        + config.margin_pixels
    )
    map_y = (
        (board_points[:, 1] + board_rows * config.spacing_mm / 2.0)
        * pixels_per_mm
        + config.margin_pixels
    )
    invalid = (scale <= 0) | ~np.isfinite(map_x) | ~np.isfinite(map_y)
    map_x[invalid] = -1
    map_y[invalid] = -1
    return (
        map_x.reshape(camera.height, camera.width).astype(np.float32),
        map_y.reshape(camera.height, camera.width).astype(np.float32),
    )


def _apply_degradation(
    image: np.ndarray, degradation: ImageDegradation
) -> np.ndarray:
    degradation.validate()
    rng = np.random.default_rng(degradation.seed)
    result = image.astype(np.float32)
    if degradation.brightness_gradient > 0:
        height, width = result.shape
        direction = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
        gradient = np.cos(direction) * xx + np.sin(direction) * yy
        result *= 1.0 + degradation.brightness_gradient * gradient * 0.5
    result = np.clip(result, 0, 255).astype(np.uint8)

    if degradation.gaussian_blur_kernel > 1:
        kernel = degradation.gaussian_blur_kernel
        result = cv2.GaussianBlur(result, (kernel, kernel), 0)
    if degradation.motion_blur_length > 1:
        length = degradation.motion_blur_length
        kernel = np.zeros((length, length), dtype=np.float32)
        kernel[length // 2, :] = 1.0 / length
        result = cv2.filter2D(result, -1, kernel)
    if degradation.gaussian_noise_sigma > 0:
        noise = rng.normal(0, degradation.gaussian_noise_sigma, result.shape)
        result = np.clip(result.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if degradation.occlusion_fraction > 0:
        height, width = result.shape
        target_area = height * width * degradation.occlusion_fraction
        rectangle_count = max(1, round(degradation.occlusion_fraction * 10))
        side = np.sqrt(target_area / rectangle_count)
        for _ in range(rectangle_count):
            rect_width = max(1, round(side * rng.uniform(0.6, 1.4)))
            rect_height = max(1, round(side * rng.uniform(0.6, 1.4)))
            x0 = int(rng.integers(0, max(width - rect_width, 1)))
            y0 = int(rng.integers(0, max(height - rect_height, 1)))
            cv2.rectangle(
                result,
                (x0, y0),
                (min(x0 + rect_width, width - 1), min(y0 + rect_height, height - 1)),
                int(rng.integers(0, 256)),
                -1,
            )
    if degradation.jpeg_quality < 100:
        success, encoded = cv2.imencode(
            ".jpg",
            result,
            [cv2.IMWRITE_JPEG_QUALITY, degradation.jpeg_quality],
        )
        if not success:
            raise RuntimeError("JPEG simulation failed")
        result = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return result


def render_camera_view(
    board_image: np.ndarray,
    board_config: BoardConfig,
    camera: CameraModel,
    pose: BoardPose,
    degradation: ImageDegradation = ImageDegradation(),
) -> SimulationResult:
    board_config.validate()
    camera.validate()
    pose.validate()
    if board_image.ndim != 2:
        raise ValueError("board_image must be grayscale")

    map_x, map_y = _camera_remap(board_config, camera, pose)
    rendered = cv2.remap(
        board_image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=210,
    )
    rendered = _apply_degradation(rendered, degradation)

    marker_col_origin = (
        (board_config.cols - 1) / 2.0
        if board_config.marker_style in ("ring_target", "ring_anchor")
        else board_config.cols / 2.0
    )
    marker_row_origin = (
        (board_config.rows - 1) / 2.0
        if board_config.marker_style in ("ring_target", "ring_anchor")
        else board_config.rows / 2.0
    )
    marker_xy = np.array(
        [
            [
                (col - marker_col_origin) * board_config.spacing_mm,
                (row - marker_row_origin) * board_config.spacing_mm,
            ]
            for row, col in board_config.marker_positions
        ],
        dtype=np.float64,
    )
    projected_markers = _project_board_points(marker_xy, camera, pose)
    marker_centres = {
        position: (float(point[0]), float(point[1]))
        for position, point in zip(board_config.marker_positions, projected_markers)
    }
    half_span_mm = (
        board_config.spacing_mm / 2.0
        if board_config.marker_style in ("ring_target", "ring_anchor")
        else board_config.marker_span_cells * board_config.spacing_mm / 2.0
    )
    marker_corners = {}
    local_corners = np.array(
        [
            [-half_span_mm, -half_span_mm],
            [half_span_mm, -half_span_mm],
            [half_span_mm, half_span_mm],
            [-half_span_mm, half_span_mm],
        ],
        dtype=np.float64,
    )
    for position, centre_xy in zip(board_config.marker_positions, marker_xy):
        marker_corners[position] = _project_board_points(
            local_corners + centre_xy,
            camera,
            pose,
        )
    if board_config.marker_style in ("ring_target", "ring_anchor"):
        checker_xy = marker_xy
    else:
        checker_xy = np.array(
            [
                [
                    (col - board_config.cols / 2.0)
                    * board_config.spacing_mm,
                    (row - board_config.rows / 2.0)
                    * board_config.spacing_mm,
                ]
                for row in range(board_config.rows + 1)
                for col in range(board_config.cols + 1)
            ],
            dtype=np.float64,
        )
    return SimulationResult(
        image=rendered,
        marker_centres=marker_centres,
        marker_corners=marker_corners,
        checker_corners=_project_board_points(checker_xy, camera, pose),
        camera=camera,
        pose=pose,
    )


def evaluate_decoding(
    simulation: SimulationResult,
    markers: Sequence[DecodedMarker],
    elapsed_seconds: float,
    minimum_marker_pixels: float = DEFAULT_MINIMUM_MARKER_PIXELS,
) -> DecodeEvaluation:
    expected = set(simulation.marker_centres)
    height, width = simulation.image.shape[:2]
    visible = {
        key
        for key, corners in simulation.marker_corners.items()
        if np.all(corners[:, 0] >= 0)
        and np.all(corners[:, 0] < width)
        and np.all(corners[:, 1] >= 0)
        and np.all(corners[:, 1] < height)
    }
    decodable = {
        key
        for key in visible
        if min(
            np.linalg.norm(
                np.roll(simulation.marker_corners[key], -1, axis=0)
                - simulation.marker_corners[key],
                axis=1,
            )
        )
        >= minimum_marker_pixels
    }
    detected = {(marker.payload.row, marker.payload.col): marker for marker in markers}
    correct_keys = expected & set(detected)
    errors = [
        np.linalg.norm(
            np.asarray(detected[key].image_xy)
            - np.asarray(simulation.marker_centres[key])
        )
        for key in correct_keys
    ]
    correct_count = len(correct_keys)
    detected_count = len(detected)
    return DecodeEvaluation(
        expected_markers=len(expected),
        visible_markers=len(visible),
        decodable_markers=len(decodable),
        detected_markers=detected_count,
        correct_markers=correct_count,
        false_positives=len(set(detected) - expected),
        recall=correct_count / len(expected) if expected else 1.0,
        visible_recall=len(correct_keys & visible) / len(visible) if visible else 1.0,
        decodable_recall=(
            len(correct_keys & decodable) / len(decodable) if decodable else 1.0
        ),
        precision=correct_count / detected_count if detected_count else 0.0,
        mean_centre_error_px=float(np.mean(errors)) if errors else float("nan"),
        max_centre_error_px=float(np.max(errors)) if errors else float("nan"),
        elapsed_seconds=elapsed_seconds,
    )


def count_size_qualified_markers(
    simulation: SimulationResult,
    minimum_marker_pixels: float = DEFAULT_MINIMUM_MARKER_PIXELS,
) -> int:
    height, width = simulation.image.shape[:2]
    count = 0
    for corners in simulation.marker_corners.values():
        visible = (
            np.all(corners[:, 0] >= 0)
            and np.all(corners[:, 0] < width)
            and np.all(corners[:, 1] >= 0)
            and np.all(corners[:, 1] < height)
        )
        if not visible:
            continue
        edge_lengths = np.linalg.norm(
            np.roll(corners, -1, axis=0) - corners,
            axis=1,
        )
        if float(np.min(edge_lengths)) >= minimum_marker_pixels:
            count += 1
    return count


def random_pose(
    rng: np.random.Generator,
    base_distance_mm: float,
    max_tilt_deg: float,
    max_roll_deg: float,
    max_shift_mm: float,
    distance_variation: float = 0.15,
) -> BoardPose:
    if base_distance_mm <= 0:
        raise ValueError("base_distance_mm must be positive")
    if not 0.0 <= distance_variation < 1.0:
        raise ValueError("distance_variation must be in [0, 1)")
    return BoardPose(
        rx_deg=float(rng.uniform(-max_tilt_deg, max_tilt_deg)),
        ry_deg=float(rng.uniform(-max_tilt_deg, max_tilt_deg)),
        rz_deg=float(rng.uniform(-max_roll_deg, max_roll_deg)),
        tx_mm=float(rng.uniform(-max_shift_mm, max_shift_mm)),
        ty_mm=float(rng.uniform(-max_shift_mm, max_shift_mm)),
        tz_mm=float(
            base_distance_mm
            * rng.uniform(1.0 - distance_variation, 1.0 + distance_variation)
        ),
    )
