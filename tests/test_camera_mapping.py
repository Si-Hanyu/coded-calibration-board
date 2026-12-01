import json

import cv2
import numpy as np
import pytest

from calibboard.cli import main
from calibboard.camera_mapping import (
    CameraMapping,
    calibrate_camera_images,
    decode_board_view,
    fit_camera_mapping,
)
from calibboard.decoder import CoordinatePair
from calibboard.generator import BoardConfig, generate_board, save_metadata
from calibboard.simulator import (
    BoardPose,
    CameraModel,
    ImageDegradation,
    _project_board_points,
    render_camera_view,
)


def _views(k1=0.0, k2=0.0):
    positions = tuple(
        (row, col) for row in range(8) for col in range(16)
    )
    config = BoardConfig(
        8, 16, 5.0, positions,
        cell_pixels=120, margin_pixels=120, marker_style="ring_target",
    )
    board = generate_board(config)
    camera_a = CameraModel(
        width=500, height=440, fx=1000, fy=1000, cx=250, cy=220,
        k1=k1, k2=k2,
    )
    camera_b = CameraModel(
        width=500, height=440, fx=1020, fy=980, cx=250, cy=220,
        k1=k1, k2=k2,
    )
    pose_a = BoardPose(rx_deg=5, ry_deg=-6, tx_mm=-28, tz_mm=100)
    pose_b = BoardPose(rx_deg=-4, ry_deg=7, rz_deg=3, tx_mm=28, tz_mm=100)
    degradation = ImageDegradation(
        gaussian_noise_sigma=0.6, gaussian_blur_kernel=3, seed=9
    )
    view_a = render_camera_view(board, config, camera_a, pose_a, degradation)
    view_b = render_camera_view(board, config, camera_b, pose_b, degradation)
    return config, view_a, view_b


def _held_out_error(mapping, config, view_a, view_b):
    # Compare against ground-truth projections, not fitting residuals.
    board = np.asarray([
        [(col - (config.cols - 1) / 2) * config.spacing_mm,
         (row - (config.rows - 1) / 2) * config.spacing_mm]
        for row, col in ((1, 10), (3, 12), (5, 14))
    ], dtype=np.float64)
    source = _project_board_points(board, view_a.camera, view_a.pose)
    expected = _project_board_points(board, view_b.camera, view_b.pose)
    return np.linalg.norm(mapping.map_pixels(source) - expected, axis=1)


@pytest.mark.parametrize("distortion", [(0, 0), (-0.08, 0.02)])
def test_partial_cameras_map_without_shared_targets(distortion):
    config, view_a, view_b = _views(*distortion)
    pairs_a = decode_board_view(view_a.image, config)
    pairs_b = decode_board_view(view_b.image, config)
    assert len(pairs_a) >= 20 and len(pairs_b) >= 20
    assert {(p.row, p.col) for p in pairs_a}.isdisjoint(
        {(p.row, p.col) for p in pairs_b}
    )
    mapping = calibrate_camera_images(
        view_a.image, view_b.image, config,
        view_a.camera if distortion[0] else None,
        view_b.camera if distortion[0] else None,
    )
    assert mapping.inliers_a >= 20 and mapping.inliers_b >= 20
    assert np.max(_held_out_error(mapping, config, view_a, view_b)) < (
        0.7 if distortion[0] else 0.5
    )
    assert mapping.to_dict()["matrix_pixel_space"] == (
        "undistorted" if distortion[0] else "raw"
    )
    restored = CameraMapping.from_dict(mapping.to_dict())
    assert np.allclose(
        restored.map_pixels(np.array([[300., 240.]])),
        mapping.map_pixels(np.array([[300., 240.]])),
    )


def test_mapping_rejects_incomplete_or_mismatched_inputs():
    points = [
        CoordinatePair(
            (float(col), float(row)), (float(col * 20), float(row * 20)),
            row, col, True,
        )
        for row in range(2) for col in range(2)
    ]
    with pytest.raises(ValueError, match="both cameras"):
        fit_camera_mapping(points, points, camera_a=CameraModel())
    with pytest.raises(ValueError, match="at least four"):
        fit_camera_mapping(points[:3], points)
    altered = list(points)
    altered[0] = CoordinatePair((9.0, 9.0), (0.0, 0.0), 0, 0, True)
    with pytest.raises(ValueError, match="disagree"):
        fit_camera_mapping(points, altered)


def test_cli_maps_two_partial_images_with_metadata(tmp_path):
    config, view_a, view_b = _views()
    path_a, path_b = tmp_path / "a.png", tmp_path / "b.png"
    metadata, output = tmp_path / "board.json", tmp_path / "mapping.json"
    assert cv2.imwrite(str(path_a), view_a.image)
    assert cv2.imwrite(str(path_b), view_b.image)
    save_metadata(config, metadata)
    assert main([
        "map-cameras", str(path_a), str(path_b),
        "--metadata", str(metadata), "--output", str(output),
    ]) == 0
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["inliers_a"] >= 20
    assert data["inliers_b"] >= 20
    assert data["matrix_pixel_space"] == "raw"


def test_coded_checkerboard_also_maps_disjoint_views():
    from calibboard.generator import choose_marker_positions

    config = BoardConfig(
        8, 16, 5.0, choose_marker_positions(8, 16, 3),
        cell_pixels=120, margin_pixels=120, marker_style="bullseye",
    )
    board = generate_board(config)
    camera = CameraModel(
        width=500, height=440, fx=1000, fy=1000, cx=250, cy=220
    )
    images = [
        render_camera_view(
            board, config, camera, BoardPose(tx_mm=shift, tz_mm=100)
        ).image
        for shift in (-28, 28)
    ]
    result = calibrate_camera_images(images[0], images[1], config)
    assert result.inliers_a >= 4 and result.inliers_b >= 4
    assert result.mean_error_a_px < 0.1
    assert result.mean_error_b_px < 0.1
