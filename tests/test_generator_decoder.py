import cv2
import numpy as np

from calibboard.codec import MarkerPayload
from calibboard.decoder import (
    DecodeCancelled,
    build_correspondences,
    decode_image,
    decode_rectified,
    marker_correspondences,
)
from calibboard.generator import (
    BoardConfig,
    _render_marker,
    choose_marker_positions,
    generate_board,
)


def test_rendered_marker_decodes_after_perspective_warp():
    marker = _render_marker(MarkerPayload(7, 11, 5.0), 320)
    source = np.float32([[0, 0], [319, 0], [319, 319], [0, 319]])
    target = np.float32([[18, 7], [303, 20], [315, 304], [5, 315]])
    transform = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(marker, transform, (320, 320), borderValue=255)
    inverse = cv2.getPerspectiveTransform(target, source)
    rectified = cv2.warpPerspective(warped, inverse, (320, 320), borderValue=255)
    assert decode_rectified(rectified)[0] == MarkerPayload(7, 11, 5.0)


def test_rectified_fallback_recovers_small_alignment_error():
    payload = MarkerPayload(7, 9, 5.0)
    marker = _render_marker(payload, 320)
    transform = np.float32(
        [[0.94, 0, (1 - 0.94) * 160 - 4], [0, 0.94, (1 - 0.94) * 160 - 4]]
    )
    shifted = cv2.warpAffine(marker, transform, (320, 320), borderValue=255)
    assert decode_rectified(shifted)[0] == payload


def test_generated_board_has_expected_size():
    config = BoardConfig(8, 10, 5.0, ((2, 2), (2, 6), (6, 2), (6, 6)))
    image = generate_board(config)
    assert image.shape == (8 * 160 + 320, 10 * 160 + 320)
    assert image.dtype == np.uint8


def test_generated_board_markers_are_detected():
    config = BoardConfig(
        rows=8,
        cols=10,
        spacing_mm=5.0,
        marker_positions=((2, 2), (2, 6), (6, 2), (6, 6)),
    )
    markers = decode_image(generate_board(config))
    assert {(marker.payload.row, marker.payload.col) for marker in markers} == set(
        config.marker_positions
    )


def test_bullseye_markers_decode_with_precise_centres():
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
    markers = decode_image(generate_board(config))
    assert {(marker.payload.row, marker.payload.col) for marker in markers} == set(
        positions
    )
    assert all(marker.center_method == "bullseye" for marker in markers)
    for marker in markers:
        expected = np.array(
            [
                config.margin_pixels + marker.payload.col * config.cell_pixels,
                config.margin_pixels + marker.payload.row * config.cell_pixels,
            ]
        )
        assert np.linalg.norm(np.asarray(marker.image_xy) - expected) < 0.02


def test_low_resolution_generated_board_markers_are_detected():
    positions = ((1, 7), (4, 1), (4, 4), (4, 7))
    config = BoardConfig(
        6,
        8,
        5.0,
        positions,
        cell_pixels=80,
        margin_pixels=80,
    )
    markers = decode_image(generate_board(config))
    assert {(marker.payload.row, marker.payload.col) for marker in markers} == set(
        positions
    )


def test_decode_can_be_cancelled():
    config = BoardConfig(6, 8, 5.0, ((1, 1),), cell_pixels=80)
    with np.testing.assert_raises(DecodeCancelled):
        decode_image(generate_board(config), cancelled=lambda: True)


def test_marker_correspondences_do_not_require_board_dimensions():
    positions = ((1, 1), (1, 4), (4, 1), (4, 4))
    config = BoardConfig(6, 6, 5.0, positions, cell_pixels=100)
    markers = decode_image(generate_board(config))
    pairs = marker_correspondences(markers)
    assert len(pairs) == len(positions)
    assert {
        (pair.row, pair.col, pair.physical_xy) for pair in pairs
    } == {
        (row, col, (col * 5.0, row * 5.0)) for row, col in positions
    }
    assert all(pair.encoded for pair in pairs)


def test_decode_reports_monotonic_progress_to_completion():
    config = BoardConfig(6, 8, 5.0, ((1, 1),), cell_pixels=80)
    updates = []
    decode_image(
        generate_board(config),
        progress=lambda fraction, _phase: updates.append(fraction),
    )
    assert updates == sorted(updates)
    assert updates[0] > 0
    assert updates[-1] == 1.0


def test_noisy_perspective_board_decodes_and_associates_points():
    config = BoardConfig(
        8,
        10,
        5.0,
        ((2, 2), (2, 6), (6, 2), (6, 6)),
        cell_pixels=100,
        margin_pixels=100,
    )
    image = generate_board(config)
    height, width = image.shape
    source = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    target = np.float32(
        [[35, 20], [width - 55, 5], [width - 15, height - 25], [10, height - 5]]
    )
    distorted = cv2.warpPerspective(
        image,
        cv2.getPerspectiveTransform(source, target),
        (width, height),
        borderValue=255,
    )
    noise = np.random.default_rng(4).normal(0, 3, distorted.shape)
    distorted = np.clip(distorted.astype(float) + noise, 0, 255).astype(np.uint8)

    markers = decode_image(distorted)
    assert {(marker.payload.row, marker.payload.col) for marker in markers} == set(
        config.marker_positions
    )
    pairs = build_correspondences(
        distorted, markers, config.rows, config.cols, refine_unencoded=False
    )
    assert {pair.physical_xy for pair in pairs} == {
        (-15.0, -10.0),
        (5.0, -10.0),
        (-15.0, 10.0),
        (5.0, 10.0),
    }
