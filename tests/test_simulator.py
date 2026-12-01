import numpy as np

from calibboard.decoder import decode_image
from calibboard.generator import BoardConfig, generate_board
from calibboard.simulator import (
    BoardPose,
    CameraModel,
    ImageDegradation,
    count_size_qualified_markers,
    evaluate_decoding,
    random_pose,
    render_camera_view,
)


def test_front_view_projects_board_centre_to_principal_point():
    config = BoardConfig(
        8,
        10,
        5.0,
        ((4, 5),),
        cell_pixels=120,
        margin_pixels=120,
    )
    camera = CameraModel(width=800, height=600, fx=900, fy=900, cx=400, cy=300)
    simulation = render_camera_view(
        generate_board(config),
        config,
        camera,
        BoardPose(tz_mm=100),
    )
    assert np.allclose(simulation.marker_centres[(4, 5)], (400, 300))


def test_simulated_pose_decodes_and_matches_ground_truth():
    positions = ((2, 2), (2, 6), (6, 2), (6, 6))
    config = BoardConfig(
        8,
        10,
        5.0,
        positions,
        cell_pixels=120,
        margin_pixels=120,
    )
    simulation = render_camera_view(
        generate_board(config),
        config,
        CameraModel(k1=-0.03, k2=0.01),
        BoardPose(rx_deg=5, ry_deg=-6, rz_deg=4, tz_mm=110),
        ImageDegradation(
            gaussian_noise_sigma=1.0,
            gaussian_blur_kernel=3,
            jpeg_quality=95,
            seed=7,
        ),
    )
    markers = decode_image(
        simulation.image,
        use_partial_fallback=True,
        expected_marker_count=len(positions),
    )
    evaluation = evaluate_decoding(simulation, markers, 0.1)
    assert evaluation.correct_markers == len(positions)
    assert evaluation.visible_markers == len(positions)
    assert evaluation.decodable_markers == len(positions)
    assert evaluation.visible_recall == 1.0
    assert evaluation.decodable_recall == 1.0
    assert evaluation.false_positives == 0
    assert evaluation.mean_centre_error_px < 3.0


def test_bullseye_pose_uses_high_precision_centres():
    positions = ((2, 2), (2, 6), (6, 2), (6, 6))
    config = BoardConfig(
        8,
        10,
        5.0,
        positions,
        cell_pixels=120,
        margin_pixels=120,
        marker_style="bullseye",
    )
    simulation = render_camera_view(
        generate_board(config),
        config,
        CameraModel(k1=-0.03, k2=0.01),
        BoardPose(rx_deg=5, ry_deg=-6, rz_deg=4, tz_mm=110),
        ImageDegradation(
            gaussian_noise_sigma=1.0,
            gaussian_blur_kernel=3,
            jpeg_quality=95,
            seed=7,
        ),
    )
    markers = decode_image(
        simulation.image,
        use_partial_fallback=True,
        expected_marker_count=len(positions),
    )
    assert len(markers) == len(positions)
    assert all(marker.center_method == "bullseye" for marker in markers)
    errors = [
        np.linalg.norm(
            np.asarray(marker.image_xy)
            - simulation.marker_centres[(marker.payload.row, marker.payload.col)]
        )
        for marker in markers
    ]
    assert max(errors) < 0.2


def test_evaluation_excludes_clipped_markers_from_visible_recall():
    positions = ((2, 2), (2, 6), (6, 2), (6, 6))
    config = BoardConfig(8, 10, 5.0, positions, cell_pixels=120)
    simulation = render_camera_view(
        generate_board(config),
        config,
        CameraModel(width=400, height=300, fx=900, fy=900, cx=200, cy=150),
        BoardPose(tx_mm=20, tz_mm=100),
    )
    evaluation = evaluate_decoding(simulation, (), 0.1)
    assert evaluation.visible_markers < evaluation.expected_markers


def test_size_qualified_count_excludes_small_or_clipped_markers():
    positions = ((2, 2), (2, 6), (6, 2), (6, 6))
    config = BoardConfig(8, 10, 5.0, positions, cell_pixels=120)
    simulation = render_camera_view(
        generate_board(config),
        config,
        CameraModel(width=400, height=300, fx=900, fy=900, cx=200, cy=150),
        BoardPose(tx_mm=20, tz_mm=100),
    )
    assert count_size_qualified_markers(simulation) < len(positions)


def test_random_pose_respects_distance_variation():
    rng = np.random.default_rng(3)
    poses = [
        random_pose(rng, 100.0, 10.0, 10.0, 5.0, distance_variation=0.5)
        for _ in range(50)
    ]
    assert all(50.0 <= pose.tz_mm <= 150.0 for pose in poses)
    assert min(pose.tz_mm for pose in poses) < 70.0
    assert max(pose.tz_mm for pose in poses) > 130.0
