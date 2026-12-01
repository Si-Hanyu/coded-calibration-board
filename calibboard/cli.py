from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from . import __version__
from .calibration import fit_calibration
from .camera_mapping import calibrate_camera_images
from .decoder import decode_image
from .generator import (
    BoardConfig,
    choose_marker_positions,
    generate_board,
    load_metadata,
    ring_anchor_positions,
    save_board,
    save_metadata,
)
from .simulator import CameraModel


def _parse_positions(value: str):
    positions = []
    for item in value.split(","):
        row, col = item.split(":")
        positions.append((int(row), int(col)))
    return tuple(positions)


def _generate(args: argparse.Namespace) -> int:
    if args.marker_style == "ring_target":
        positions = tuple(
            (row, col)
            for row in range(args.rows)
            for col in range(args.cols)
        )
    elif args.marker_style == "ring_anchor":
        anchors = set(ring_anchor_positions(args.rows, args.cols))
        positions = tuple(
            (row, col)
            for row in range(args.rows)
            for col in range(args.cols)
            if (row, col) not in anchors
        )
    else:
        positions = (
            _parse_positions(args.markers)
            if args.markers
            else choose_marker_positions(args.rows, args.cols, args.marker_stride)
        )
    config = BoardConfig(
        rows=args.rows,
        cols=args.cols,
        spacing_mm=args.spacing,
        marker_positions=positions,
        cell_pixels=args.cell_pixels,
        margin_pixels=args.margin_pixels,
        marker_span_cells=args.marker_span,
        marker_style=args.marker_style,
    )
    image = generate_board(config)
    save_board(image, args.output)
    if args.metadata:
        save_metadata(config, args.metadata)
    return 0


def _decode(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(args.image)
    markers = decode_image(
        image,
        ring_spacing_mm=args.ring_spacing,
        ring_rows=args.board_rows,
        ring_cols=args.board_cols,
        ring_anchor_positions=(
            ring_anchor_positions(args.board_rows, args.board_cols)
            if args.ring_anchor
            and args.board_rows is not None
            and args.board_cols is not None
            else ()
        ),
    )
    result = []
    for item in markers:
        is_ring = item.center_method.startswith("ring_circle")
        if args.board_rows is not None and is_ring:
            physical_xy = (
                (item.payload.col - (args.board_cols - 1) / 2.0)
                * item.payload.spacing_mm,
                (item.payload.row - (args.board_rows - 1) / 2.0)
                * item.payload.spacing_mm,
            )
        elif args.board_rows is not None:
            physical_xy = item.payload.centered_physical_xy(
                args.board_rows, args.board_cols
            )
        else:
            physical_xy = item.board_xy
        result.append({
            "row": item.payload.row,
            "col": item.payload.col,
            "spacing_mm": item.payload.spacing_mm,
            "physical_xy_mm": physical_xy,
            "image_xy_px": item.image_xy,
            "rotation_ccw": item.rotation,
            "mirrored": item.mirrored,
            "center_method": item.center_method,
        })
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result else 2


def _calibrate(args: argparse.Namespace) -> int:
    content = json.loads(args.points.read_text(encoding="utf-8"))
    pixels = np.asarray([item["pixel"] for item in content], dtype=np.float64)
    physical = np.asarray([item["physical"] for item in content], dtype=np.float64)
    result = fit_calibration(
        pixels,
        physical,
        mode=args.mode,
        weight=args.weight,
        error_threshold_px=args.error_threshold,
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def _map_cameras(args: argparse.Namespace) -> int:
    config = load_metadata(args.metadata)
    images = [
        cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        for path in (args.image_a, args.image_b)
    ]
    for path, image in zip((args.image_a, args.image_b), images):
        if image is None:
            raise FileNotFoundError(path)
    camera_a = camera_b = None
    if args.camera_a is not None and args.camera_b is not None:
        camera_a = CameraModel(
            **json.loads(args.camera_a.read_text(encoding="utf-8"))
        )
        camera_b = CameraModel(
            **json.loads(args.camera_b.read_text(encoding="utf-8"))
        )
    result = calibrate_camera_images(
        images[0], images[1], config, camera_a, camera_b,
    )
    content = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(content, encoding="utf-8")
    else:
        print(content)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="calibboard")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="generate an encoded board")
    generate.add_argument("--rows", type=int, required=True, help="checker rows")
    generate.add_argument("--cols", type=int, required=True, help="checker columns")
    generate.add_argument("--spacing", type=float, required=True, help="cell size in mm")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--metadata", type=Path)
    generate.add_argument("--markers", help="comma-separated row:col positions")
    generate.add_argument("--marker-stride", type=int, default=3)
    generate.add_argument("--cell-pixels", type=int, default=160)
    generate.add_argument("--margin-pixels", type=int, default=160)
    generate.add_argument("--marker-span", type=float, default=2.0)
    generate.add_argument(
        "--marker-style",
        choices=["classic", "bullseye", "ring_target", "ring_anchor"],
        default="classic",
    )
    generate.set_defaults(handler=_generate)

    decode = commands.add_parser("decode", help="detect and decode markers")
    decode.add_argument("image", type=Path)
    decode.add_argument("--ring-spacing", type=float)
    decode.add_argument("--board-rows", type=int)
    decode.add_argument("--board-cols", type=int)
    decode.add_argument(
        "--ring-anchor",
        action="store_true",
        help="use sparse three-arc correction for a ring_anchor board",
    )
    decode.set_defaults(handler=_decode)

    calibrate = commands.add_parser("calibrate", help="fit pixel-to-physical mapping")
    calibrate.add_argument("points", type=Path)
    calibrate.add_argument(
        "--mode",
        choices=["projective", "affine", "similarity"],
        default="projective",
    )
    calibrate.add_argument(
        "--weight",
        choices=["least_squares", "huber", "tukey"],
        default="huber",
    )
    calibrate.add_argument("--error-threshold", type=float, default=1.0)
    calibrate.set_defaults(handler=_calibrate)

    mapping = commands.add_parser(
        "map-cameras", help="map two partial images of the same planar board"
    )
    mapping.add_argument("image_a", type=Path)
    mapping.add_argument("image_b", type=Path)
    mapping.add_argument("--metadata", type=Path, required=True)
    mapping.add_argument("--camera-a", type=Path, help="CameraModel JSON for A")
    mapping.add_argument("--camera-b", type=Path, help="CameraModel JSON for B")
    mapping.add_argument("--output", type=Path)
    mapping.set_defaults(handler=_map_cameras)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "decode" and ((args.board_rows is None) != (args.board_cols is None)):
        raise ValueError("--board-rows and --board-cols must be supplied together")
    if args.command == "map-cameras" and (
        (args.camera_a is None) != (args.camera_b is None)
    ):
        raise ValueError("--camera-a and --camera-b must be supplied together")
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
