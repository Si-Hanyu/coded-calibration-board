"""Repeatable radial-distortion sensitivity study for encoded board designs."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from .calibration import fit_calibration
from .decoder import (
    CoordinatePair,
    build_correspondences,
    decode_image,
    marker_correspondences,
    ring_marker_correspondences,
)
from .generator import BoardConfig, generate_board
from .simulator import (
    BoardPose,
    CameraModel,
    ImageDegradation,
    evaluate_decoding,
    random_pose,
    render_camera_view,
)


DEFAULT_DISTORTION_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25)


@dataclass(frozen=True)
class DistortionStudyRow:
    board_style: str
    distortion_scale: float
    samples: int
    expected_markers: int
    detected_markers: int
    correct_markers: int
    recall: float
    precision: float
    mean_centre_error_px: float
    p95_centre_error_px: float
    raw_homography_error_px: float
    undistorted_homography_error_px: float
    decoded_grid_corrections: int


@dataclass(frozen=True)
class MultiViewCalibrationRow:
    board_style: str
    feature_method: str
    distortion_scale: float
    train_views: int
    validation_views: int
    mean_features_per_train_view: float
    focal_length_error_percent: float
    principal_point_error_px: float
    k1_error: float
    k2_error: float
    validation_reprojection_error_px: float


def _study_configs() -> tuple[BoardConfig, BoardConfig]:
    """Return boards with identical 4x4 feature grids spanning 60x60 mm."""
    target_positions = tuple(
        (row, col) for row in range(4) for col in range(4)
    )
    ring = BoardConfig(
        rows=4,
        cols=4,
        spacing_mm=20.0,
        marker_positions=target_positions,
        cell_pixels=160,
        margin_pixels=160,
        marker_style="ring_target",
    )
    checker = BoardConfig(
        rows=8,
        cols=8,
        spacing_mm=10.0,
        marker_positions=tuple(
            (row, col) for row in (1, 3, 5, 7) for col in (1, 3, 5, 7)
        ),
        cell_pixels=160,
        margin_pixels=160,
        marker_span_cells=1.5,
        marker_style="bullseye",
    )
    return checker, ring


def _undistort_pixels(pixels: np.ndarray, camera: CameraModel) -> np.ndarray:
    return cv2.undistortPoints(
        np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2),
        camera.matrix,
        camera.distortion,
        P=camera.matrix,
    ).reshape(-1, 2)


def _homography_error(
    markers,
    config: BoardConfig,
    camera: CameraModel,
    undistort: bool,
) -> float:
    if config.marker_style == "ring_target":
        pairs = ring_marker_correspondences(markers, config.rows, config.cols)
    else:
        pairs = marker_correspondences(markers, config.rows, config.cols)
    if len(pairs) < 4:
        return float("nan")
    pixels = np.asarray([pair.image_xy for pair in pairs], dtype=np.float64)
    if undistort:
        pixels = _undistort_pixels(pixels, camera)
    physical = np.asarray([pair.physical_xy for pair in pairs], dtype=np.float64)
    return fit_calibration(
        pixels,
        physical,
        mode="projective",
        weight="least_squares",
        error_threshold_px=float("inf"),
    ).mean_pixel_error


def _finite_mean(values: Iterable[float]) -> float:
    finite = np.asarray([value for value in values if np.isfinite(value)])
    return float(np.mean(finite)) if len(finite) else float("nan")


def _decode_simulation(
    image: np.ndarray, config: BoardConfig
):
    return decode_image(
        image,
        use_partial_fallback=True,
        expected_marker_count=len(config.marker_positions),
        ring_spacing_mm=(
            config.spacing_mm if config.marker_style == "ring_target" else None
        ),
        ring_rows=config.rows,
        ring_cols=config.cols,
    )


def run_distortion_study(
    samples_per_level: int = 12,
    distortion_scales: Sequence[float] = DEFAULT_DISTORTION_SCALES,
    seed: int = 20260924,
) -> list[DistortionStudyRow]:
    """Evaluate both designs with identical poses at each radial distortion level."""
    if samples_per_level < 1:
        raise ValueError("samples_per_level must be positive")
    if not distortion_scales or any(scale < 0 for scale in distortion_scales):
        raise ValueError("distortion_scales must contain non-negative values")

    configs = _study_configs()
    boards = [(config, generate_board(config)) for config in configs]
    rng = np.random.default_rng(seed)
    poses = [
        random_pose(
            rng,
            base_distance_mm=150.0,
            max_tilt_deg=18.0,
            max_roll_deg=12.0,
            max_shift_mm=4.0,
            distance_variation=0.05,
        )
        for _ in range(samples_per_level)
    ]
    degradation = ImageDegradation(
        gaussian_noise_sigma=0.8,
        gaussian_blur_kernel=3,
        brightness_gradient=0.03,
        jpeg_quality=98,
    )
    rows = []
    for scale in distortion_scales:
        camera = CameraModel(k1=-0.08 * scale, k2=0.02 * scale)
        for config, board in boards:
            evaluations = []
            centre_errors = []
            raw_errors = []
            undistorted_errors = []
            grid_corrections = 0
            for index, pose in enumerate(poses):
                simulation = render_camera_view(
                    board,
                    config,
                    camera,
                    pose,
                    ImageDegradation(
                        **{**degradation.__dict__, "seed": seed + index}
                    ),
                )
                started = time.perf_counter()
                markers = _decode_simulation(simulation.image, config)
                evaluations.append(
                    evaluate_decoding(
                        simulation, markers, time.perf_counter() - started
                    )
                )
                by_key = {
                    (marker.payload.row, marker.payload.col): marker
                    for marker in markers
                }
                for key, marker in by_key.items():
                    if key not in simulation.marker_centres:
                        continue
                    centre_errors.append(
                        float(
                            np.linalg.norm(
                                np.asarray(marker.image_xy)
                                - simulation.marker_centres[key]
                            )
                        )
                    )
                    grid_corrections += int(
                        marker.center_method.endswith("_grid_corrected")
                    )
                raw_errors.append(
                    _homography_error(markers, config, camera, undistort=False)
                )
                undistorted_errors.append(
                    _homography_error(markers, config, camera, undistort=True)
                )

            expected = sum(item.expected_markers for item in evaluations)
            detected = sum(item.detected_markers for item in evaluations)
            correct = sum(item.correct_markers for item in evaluations)
            rows.append(
                DistortionStudyRow(
                    board_style=config.marker_style,
                    distortion_scale=float(scale),
                    samples=samples_per_level,
                    expected_markers=expected,
                    detected_markers=detected,
                    correct_markers=correct,
                    recall=correct / expected,
                    precision=correct / detected if detected else 0.0,
                    mean_centre_error_px=_finite_mean(centre_errors),
                    p95_centre_error_px=(
                        float(np.percentile(centre_errors, 95))
                        if centre_errors
                        else float("nan")
                    ),
                    raw_homography_error_px=_finite_mean(raw_errors),
                    undistorted_homography_error_px=_finite_mean(
                        undistorted_errors
                    ),
                    decoded_grid_corrections=grid_corrections,
                )
            )
    return rows


def _common_coverage_pairs(
    image: np.ndarray,
    markers,
    config: BoardConfig,
) -> list[CoordinatePair]:
    if config.marker_style == "ring_target":
        return ring_marker_correspondences(markers, config.rows, config.cols)
    pairs = build_correspondences(
        image,
        markers,
        config.rows,
        config.cols,
        refine_unencoded=True,
    )
    half_extent_mm = 30.0
    return [
        pair
        for pair in pairs
        if abs(pair.physical_xy[0]) <= half_extent_mm
        and abs(pair.physical_xy[1]) <= half_extent_mm
    ]


def _calibrate_views(
    views: Sequence[tuple[np.ndarray, np.ndarray]],
    image_size: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    if len(views) < 3:
        raise ValueError("at least three usable calibration views are required")
    object_points = [
        np.column_stack((physical, np.zeros(len(physical), dtype=np.float64)))
        .astype(np.float32)
        for physical, _ in views
    ]
    image_points = [pixels.astype(np.float32) for _, pixels in views]
    _, camera_matrix, distortion, _, _ = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
    )
    return camera_matrix, distortion.reshape(-1)


def _validation_reprojection_error(
    calibration_matrix: np.ndarray,
    distortion: np.ndarray,
    validation: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    errors = []
    for physical, pixels, truth in validation:
        object_points = np.column_stack(
            (physical, np.zeros(len(physical), dtype=np.float64))
        )
        solved, rotation, translation = cv2.solvePnP(
            object_points,
            pixels,
            calibration_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not solved:
            continue
        projected, _ = cv2.projectPoints(
            object_points,
            rotation,
            translation,
            calibration_matrix,
            distortion,
        )
        errors.extend(
            np.linalg.norm(projected.reshape(-1, 2) - truth, axis=1).tolist()
        )
    return _finite_mean(errors)


def run_multi_view_calibration_study(
    train_views: int = 12,
    validation_views: int = 6,
    distortion_scales: Sequence[float] = (0.0, 1.0, 1.25),
    seed: int = 20260924,
) -> list[MultiViewCalibrationRow]:
    """Compare final camera calibration using dense corners versus ring centres."""
    if train_views < 3 or validation_views < 1:
        raise ValueError("at least three train views and one validation view are required")
    if not distortion_scales or any(scale < 0 for scale in distortion_scales):
        raise ValueError("distortion_scales must contain non-negative values")

    configs = _study_configs()
    boards = [(config, generate_board(config)) for config in configs]
    rng = np.random.default_rng(seed + 1)
    poses = [
        random_pose(rng, 150.0, 22.0, 15.0, 5.0, distance_variation=0.06)
        for _ in range(train_views + validation_views)
    ]
    degradation = ImageDegradation(
        gaussian_noise_sigma=0.8,
        gaussian_blur_kernel=3,
        brightness_gradient=0.03,
        jpeg_quality=98,
    )
    results = []
    for scale in distortion_scales:
        camera = CameraModel(k1=-0.08 * scale, k2=0.02 * scale)
        for config, board in boards:
            train = []
            validation = []
            feature_counts = []
            for index, pose in enumerate(poses):
                simulation = render_camera_view(
                    board,
                    config,
                    camera,
                    pose,
                    ImageDegradation(
                        **{**degradation.__dict__, "seed": seed + index}
                    ),
                )
                markers = _decode_simulation(simulation.image, config)
                pairs = _common_coverage_pairs(simulation.image, markers, config)
                if len(pairs) < 4:
                    continue
                physical = np.asarray(
                    [pair.physical_xy for pair in pairs], dtype=np.float64
                )
                pixels = np.asarray([pair.image_xy for pair in pairs], dtype=np.float64)
                if index < train_views:
                    train.append((physical, pixels))
                    feature_counts.append(len(pairs))
                    continue
                marker_pairs = [pair for pair in pairs if pair.encoded]
                if len(marker_pairs) < 4:
                    continue
                validation_physical = np.asarray(
                    [pair.physical_xy for pair in marker_pairs], dtype=np.float64
                )
                validation_pixels = np.asarray(
                    [pair.image_xy for pair in marker_pairs], dtype=np.float64
                )
                truth = np.asarray(
                    [
                        simulation.marker_centres[(pair.row, pair.col)]
                        for pair in marker_pairs
                    ],
                    dtype=np.float64,
                )
                validation.append((validation_physical, validation_pixels, truth))
            calibration_matrix, distortion = _calibrate_views(
                train, (camera.width, camera.height)
            )
            results.append(
                MultiViewCalibrationRow(
                    board_style=config.marker_style,
                    feature_method=(
                        "dense_checker_corners"
                        if config.marker_style == "bullseye"
                        else "ring_centres"
                    ),
                    distortion_scale=float(scale),
                    train_views=len(train),
                    validation_views=len(validation),
                    mean_features_per_train_view=_finite_mean(feature_counts),
                    focal_length_error_percent=float(
                        100.0
                        * np.mean(
                            np.abs(
                                [
                                    calibration_matrix[0, 0] / camera.fx - 1.0,
                                    calibration_matrix[1, 1] / camera.fy - 1.0,
                                ]
                            )
                        )
                    ),
                    principal_point_error_px=float(
                        np.linalg.norm(
                            calibration_matrix[:2, 2]
                            - np.array([camera.cx, camera.cy])
                        )
                    ),
                    k1_error=float(abs(distortion[0] - camera.k1)),
                    k2_error=float(abs(distortion[1] - camera.k2)),
                    validation_reprojection_error_px=_validation_reprojection_error(
                        calibration_matrix,
                        distortion,
                        validation,
                    ),
                )
            )
    return results


def write_distortion_study(
    rows: Sequence[DistortionStudyRow], output: Path
) -> tuple[Path, Path]:
    """Persist machine-readable JSON and spreadsheet-friendly CSV results."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path = output.with_suffix(".json")
    csv_path = output.with_suffix(".csv")
    records = [asdict(row) for row in rows]
    json_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return json_path, csv_path


def _format_rows(rows: Sequence[DistortionStudyRow]) -> str:
    header = (
        "style        scale  recall  center_mean  H_raw   H_undistorted"
    )
    lines = [header]
    for row in rows:
        lines.append(
            f"{row.board_style:12} {row.distortion_scale:>4.2f}  "
            f"{row.recall:>6.1%}  {row.mean_centre_error_px:>11.4f}  "
            f"{row.raw_homography_error_px:>5.3f}   "
            f"{row.undistorted_homography_error_px:>12.4f}"
        )
    return "\n".join(lines)


def _format_calibration_rows(rows: Sequence[MultiViewCalibrationRow]) -> str:
    header = (
        "style        scale  features  focal_err  k1_err  validation_reprojection"
    )
    lines = [header]
    for row in rows:
        lines.append(
            f"{row.board_style:12} {row.distortion_scale:>4.2f}  "
            f"{row.mean_features_per_train_view:>8.1f}  "
            f"{row.focal_length_error_percent:>8.3f}%  "
            f"{row.k1_error:>6.4f}  "
            f"{row.validation_reprojection_error_px:>23.4f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare encoded checker and ring targets across radial distortion."
    )
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument(
        "--multi-view",
        action="store_true",
        help="Run final camera-calibration comparison instead of point-level scan.",
    )
    parser.add_argument("--train-views", type=int, default=12)
    parser.add_argument("--validation-views", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("distortion_study"),
        help="Output stem; both .json and .csv are written.",
    )
    args = parser.parse_args(argv)
    if args.multi_view:
        rows = run_multi_view_calibration_study(
            train_views=args.train_views,
            validation_views=args.validation_views,
            seed=args.seed,
        )
        print(_format_calibration_rows(rows))
        return 0
    rows = run_distortion_study(args.samples, seed=args.seed)
    json_path, csv_path = write_distortion_study(rows, args.output)
    print(_format_rows(rows))
    print(f"\nWrote {json_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
