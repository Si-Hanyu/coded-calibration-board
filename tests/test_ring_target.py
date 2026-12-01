import cv2
import numpy as np
import pytest

from calibboard.codec import DecodeError, MarkerPayload
from calibboard.decoder import (
    DecodedMarker,
    _three_arc_anchor_homography,
    _enforce_ring_grid_consistency,
    decode_image,
    decode_ring_targets,
    ring_marker_correspondences,
)
from calibboard.generator import (
    BoardConfig,
    _render_locator_anchor,
    generate_board,
    ring_anchor_positions,
)
from calibboard.ring_codec import decode_ring_bits, encode_ring_bits
from calibboard.simulator import (
    BoardPose,
    CameraModel,
    ImageDegradation,
    render_camera_view,
)


def _config() -> BoardConfig:
    rows, cols = 5, 5
    return BoardConfig(
        rows,
        cols,
        5.0,
        tuple((row, col) for row in range(rows) for col in range(cols)),
        cell_pixels=140,
        margin_pixels=100,
        marker_style="ring_target",
    )


def test_ring_code_round_trip_and_crc():
    bits = encode_ring_bits(12, 23)
    assert decode_ring_bits(bits)[:2] == (12, 23)
    damaged = bits.copy()
    damaged[4] ^= 1
    with pytest.raises(DecodeError):
        decode_ring_bits(damaged)


def test_ring_target_clean_image_decodes_all_points():
    config = _config()
    markers = decode_ring_targets(
        generate_board(config),
        config.spacing_mm,
        config.rows,
        config.cols,
    )
    assert {(item.payload.row, item.payload.col) for item in markers} == set(
        config.marker_positions
    )
    direction = [
        item for item in markers if item.center_method == "ring_circle_direction"
    ]
    assert len(direction) == 1
    assert (direction[0].payload.row, direction[0].payload.col) == (0, 0)


def test_ring_target_is_detected_without_manual_parameters():
    config = _config()
    markers = decode_image(generate_board(config))
    assert {(item.payload.row, item.payload.col) for item in markers} == set(
        config.marker_positions
    )
    assert all(item.payload.spacing_mm == 1.0 for item in markers)


def test_ring_target_decodes_under_perspective_and_noise():
    config = _config()
    simulation = render_camera_view(
        generate_board(config),
        config,
        CameraModel(k1=-0.03, k2=0.01),
        BoardPose(rx_deg=6, ry_deg=-7, rz_deg=4, tz_mm=75),
        ImageDegradation(
            gaussian_noise_sigma=1,
            gaussian_blur_kernel=3,
            brightness_gradient=0.05,
            jpeg_quality=95,
            seed=7,
        ),
    )
    markers = decode_ring_targets(
        simulation.image,
        config.spacing_mm,
        config.rows,
        config.cols,
    )
    assert len(markers) == len(config.marker_positions)
    errors = [
        np.linalg.norm(
            np.asarray(marker.image_xy)
            - simulation.marker_centres[
                (marker.payload.row, marker.payload.col)
            ]
        )
        for marker in markers
    ]
    assert max(errors) < 0.3
    pairs = ring_marker_correspondences(
        markers, config.rows, config.cols
    )
    assert (-10.0, -10.0) in {pair.physical_xy for pair in pairs}


def test_grid_consistency_repairs_misdecoded_identity():
    markers = []
    for row in range(5):
        for col in range(5):
            decoded_col = 4 if (row, col) == (4, 1) else col
            markers.append(
                DecodedMarker(
                    payload=MarkerPayload(row, decoded_col, 5.0),
                    image_xy=(100.0 + col * 40.0, 80.0 + row * 42.0),
                    corners=np.zeros((4, 2), dtype=np.float32),
                    rotation=0,
                    mirrored=False,
                    center_method="ring_circle",
                )
            )
    repaired = _enforce_ring_grid_consistency(markers, 5, 5)
    assert {(item.payload.row, item.payload.col) for item in repaired} == {
        (row, col) for row in range(5) for col in range(5)
    }
    corrected = [
        item
        for item in repaired
        if (item.payload.row, item.payload.col) == (4, 1)
    ]
    assert corrected[0].center_method.endswith("_grid_corrected")


def test_sparse_anchor_modules_improve_ring_centre_measurement():
    rows, cols = 5, 5
    anchors = ring_anchor_positions(rows, cols)
    positions = tuple(
        (row, col)
        for row in range(rows)
        for col in range(cols)
        if (row, col) not in anchors
    )
    config = BoardConfig(
        rows,
        cols,
        5.0,
        positions,
        cell_pixels=140,
        margin_pixels=100,
        marker_style="ring_anchor",
    )
    simulation = render_camera_view(
        generate_board(config),
        config,
        CameraModel(k1=-0.03, k2=0.01),
        BoardPose(rx_deg=10, ry_deg=-12, rz_deg=5, tz_mm=75),
        ImageDegradation(
            gaussian_noise_sigma=1,
            gaussian_blur_kernel=3,
            seed=7,
        ),
    )
    raw = decode_ring_targets(
        simulation.image, config.spacing_mm, rows, cols
    )
    corrected = decode_ring_targets(
        simulation.image,
        config.spacing_mm,
        rows,
        cols,
        anchor_positions=anchors,
    )
    raw_errors = [
        np.linalg.norm(
            np.asarray(marker.image_xy)
            - simulation.marker_centres[
                (marker.payload.row, marker.payload.col)
            ]
        )
        for marker in raw
    ]
    corrected_errors = [
        np.linalg.norm(
            np.asarray(marker.image_xy)
            - simulation.marker_centres[
                (marker.payload.row, marker.payload.col)
            ]
        )
        for marker in corrected
    ]
    assert len(corrected) == len(positions)
    assert np.mean(corrected_errors) < np.mean(raw_errors)
    assert any(
        marker.center_method.endswith("_anchor_corrected")
        for marker in corrected
    )


def test_three_arc_signature_rejects_missing_or_reordered_arc():
    anchor = _render_locator_anchor(192)
    corners = np.array(
        [[0, 0], [191, 0], [191, 191], [0, 191]], dtype=np.float32
    )
    assert _three_arc_anchor_homography(anchor, corners) is not None
    missing = anchor.copy()
    cv2.ellipse(missing, (96, 96), (61, 61), 0, -105, -75, 255, 18)
    assert _three_arc_anchor_homography(missing, corners) is None
    reordered = cv2.rotate(anchor, cv2.ROTATE_90_CLOCKWISE)
    assert _three_arc_anchor_homography(reordered, corners) is None


def test_missing_three_arc_anchor_keeps_raw_centres():
    config = BoardConfig(
        5, 5, 5.0,
        tuple((row, col) for row in range(5) for col in range(5)),
        cell_pixels=140,
        margin_pixels=100,
        marker_style="ring_target",
    )
    image = generate_board(config)
    raw = decode_ring_targets(image, 5.0, 5, 5)
    missing = decode_ring_targets(
        image, 5.0, 5, 5,
        anchor_positions=ring_anchor_positions(5, 5),
    )
    assert [(m.payload, m.image_xy) for m in missing] == [
        (m.payload, m.image_xy) for m in raw
    ]


def test_three_arc_anchor_full_size_board_recovers_all_ring_identities():
    rows, cols = 12, 16
    anchors = ring_anchor_positions(rows, cols)
    positions = tuple(
        (row, col)
        for row in range(rows)
        for col in range(cols)
        if (row, col) not in anchors
    )
    config = BoardConfig(
        rows, cols, 5.0, positions,
        cell_pixels=140, margin_pixels=100, marker_style="ring_anchor",
    )
    simulation = render_camera_view(
        generate_board(config),
        config,
        CameraModel(k1=-0.03, k2=0.01),
        BoardPose(rx_deg=8, ry_deg=-9, rz_deg=4, tz_mm=120),
        ImageDegradation(
            gaussian_noise_sigma=0.8, gaussian_blur_kernel=3, seed=7
        ),
    )
    raw = decode_ring_targets(simulation.image, 5.0, rows, cols)
    corrected = decode_ring_targets(
        simulation.image, 5.0, rows, cols, anchor_positions=anchors
    )

    def mean_error(markers):
        return float(np.mean([
            np.linalg.norm(
                np.asarray(marker.image_xy)
                - simulation.marker_centres[
                    (marker.payload.row, marker.payload.col)
                ]
            )
            for marker in markers
        ]))

    assert len(anchors) == 12
    assert len(corrected) == len(positions) == 180
    assert sum(
        marker.center_method.endswith("_anchor_corrected")
        for marker in corrected
    ) >= 160
    assert mean_error(corrected) < mean_error(raw)
