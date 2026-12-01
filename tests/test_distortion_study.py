import json

from calibboard.distortion_study import (
    DistortionStudyRow,
    _common_coverage_pairs,
    _study_configs,
    write_distortion_study,
)
from calibboard.decoder import decode_image
from calibboard.generator import generate_board


def test_study_configs_share_feature_count_and_coverage():
    checker, ring = _study_configs()
    assert len(checker.marker_positions) == len(ring.marker_positions) == 16
    checker_coordinates = {
        (
            (col - checker.cols / 2.0) * checker.spacing_mm,
            (row - checker.rows / 2.0) * checker.spacing_mm,
        )
        for row, col in checker.marker_positions
    }
    ring_coordinates = {
        (
            (col - (ring.cols - 1) / 2.0) * ring.spacing_mm,
            (row - (ring.rows - 1) / 2.0) * ring.spacing_mm,
        )
        for row, col in ring.marker_positions
    }
    assert checker_coordinates == ring_coordinates


def test_checker_common_coverage_uses_dense_inner_corners():
    checker, ring = _study_configs()
    checker_pairs = _common_coverage_pairs(
        generate_board(checker),
        decode_image(generate_board(checker)),
        checker,
    )
    ring_pairs = _common_coverage_pairs(
        generate_board(ring),
        decode_image(
            generate_board(ring),
            ring_spacing_mm=ring.spacing_mm,
            ring_rows=ring.rows,
            ring_cols=ring.cols,
        ),
        ring,
    )
    assert len(checker_pairs) > len(ring_pairs) == 16
    assert all(
        abs(value) <= 30.0
        for pair in checker_pairs
        for value in pair.physical_xy
    )


def test_write_distortion_study_writes_json_and_csv(tmp_path):
    row = DistortionStudyRow(
        board_style="ring_target",
        distortion_scale=1.0,
        samples=2,
        expected_markers=32,
        detected_markers=31,
        correct_markers=31,
        recall=31 / 32,
        precision=1.0,
        mean_centre_error_px=0.1,
        p95_centre_error_px=0.2,
        raw_homography_error_px=0.8,
        undistorted_homography_error_px=0.1,
        decoded_grid_corrections=0,
    )
    json_path, csv_path = write_distortion_study([row], tmp_path / "study")
    assert json.loads(json_path.read_text(encoding="utf-8"))[0]["samples"] == 2
    assert "raw_homography_error_px" in csv_path.read_text(encoding="utf-8")
