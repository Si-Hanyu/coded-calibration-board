"""Run all four CLI commands with deterministic, disjoint camera views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from calibboard import __version__
from calibboard.camera_mapping import CameraMapping
from calibboard.generator import load_metadata
from calibboard.simulator import (
    BoardPose,
    CameraModel,
    ImageDegradation,
    render_camera_view,
)


def _write_json(path: Path, data) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _cli(*args: str):
    completed = subprocess.run(
        [sys.executable, "-m", "calibboard.cli", *args],
        check=True, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    return json.loads(completed.stdout) if completed.stdout.strip() else None


def run(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    board_path = output / "board.png"
    metadata_path = output / "board.json"
    _cli(
        "generate", "--rows", "8", "--cols", "16", "--spacing", "5",
        "--marker-style", "ring_target", "--cell-pixels", "120",
        "--margin-pixels", "120", "--output", str(board_path),
        "--metadata", str(metadata_path),
    )
    config = load_metadata(metadata_path)
    board = cv2.imread(str(board_path), cv2.IMREAD_GRAYSCALE)
    cameras = [
        CameraModel(width=500, height=440, fx=1000, fy=1000, cx=250, cy=220),
        CameraModel(width=500, height=440, fx=1020, fy=980, cx=250, cy=220),
    ]
    poses = [
        BoardPose(rx_deg=5, ry_deg=-6, tx_mm=-28, tz_mm=100),
        BoardPose(rx_deg=-4, ry_deg=7, rz_deg=3, tx_mm=28, tz_mm=100),
    ]
    views = [
        render_camera_view(
            board, config, camera, pose,
            ImageDegradation(gaussian_noise_sigma=0.6, gaussian_blur_kernel=3, seed=9),
        )
        for camera, pose in zip(cameras, poses)
    ]
    decoded = []
    for label, view in zip(("a", "b"), views):
        image_path = output / f"camera_{label}.png"
        if not cv2.imwrite(str(image_path), view.image):
            raise OSError(f"Could not write {image_path}")
        markers = _cli(
            "decode", str(image_path), "--board-rows", "8", "--board-cols", "16",
            "--ring-spacing", "5",
        )
        _write_json(output / f"decoded_{label}.json", markers)
        decoded.append(markers)

    ids = [{(item["row"], item["col"]) for item in markers} for markers in decoded]
    points = [
        {"pixel": item["image_xy_px"], "physical": item["physical_xy_mm"]}
        for item in decoded[0]
    ]
    points_path = output / "points.json"
    _write_json(points_path, points)
    calibration = _cli("calibrate", str(points_path), "--weight", "huber")
    _write_json(output / "calibration.json", calibration)
    mapping_path = output / "mapping.json"
    _cli(
        "map-cameras", str(output / "camera_a.png"), str(output / "camera_b.png"),
        "--metadata", str(metadata_path), "--output", str(mapping_path),
    )
    mapping = CameraMapping.from_dict(json.loads(mapping_path.read_text(encoding="utf-8")))
    # Projected truth is available even outside each camera's image boundary.
    check_ids = [(1, 10), (3, 12), (5, 14)]
    source = np.asarray([views[0].marker_centres[key] for key in check_ids])
    expected = np.asarray([views[1].marker_centres[key] for key in check_ids])
    predicted = mapping.map_pixels(source)
    errors = np.linalg.norm(predicted - expected, axis=1)
    _write_json(output / "transfer_check.json", {
        "ids": check_ids,
        "source_a_px": source.tolist(),
        "expected_b_px": expected.tolist(),
        "mapped_b_px": predicted.tolist(),
        "errors_px": errors.tolist(),
    })
    checks = {
        "enough_decoded_points": all(len(items) >= 20 for items in ids),
        "disjoint_decoded_ids": ids[0].isdisjoint(ids[1]),
        "enough_mapping_inliers": min(mapping.inliers_a, mapping.inliers_b) >= 20,
        "calibration_error_below_0_5_px": calibration["max_pixel_error"] < 0.5,
        "transfer_error_below_0_5_px": float(errors.max()) < 0.5,
    }
    report = {
        "version": __version__,
        "passed": all(checks.values()),
        "checks": checks,
        "decoded_a": len(decoded[0]),
        "decoded_b": len(decoded[1]),
        "shared_decoded_ids": len(ids[0] & ids[1]),
        "calibration_max_error_px": calibration["max_pixel_error"],
        "transfer_max_error_px": float(errors.max()),
        "matrix_pixel_space": mapping.to_dict()["matrix_pixel_space"],
    }
    _write_json(output / "report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("example_output"))
    args = parser.parse_args()
    report = run(args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
