from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

from .codec import (
    FINDER_CELLS_BY_LAYOUT,
    GRID_SIZE,
    MarkerPayload,
    encode_grid,
)
from .ring_codec import encode_ring_bits
from .ring_anchor import ANCHOR_ARCS, ANCHOR_RADIUS_CELLS, ANCHOR_WIDTH_CELLS


@dataclass(frozen=True)
class BoardConfig:
    rows: int
    cols: int
    spacing_mm: float
    marker_positions: Tuple[Tuple[int, int], ...]
    cell_pixels: int = 160
    margin_pixels: int = 160
    marker_span_cells: float = 2.0
    marker_style: str = "classic"

    def validate(self) -> None:
        if self.rows < 2 or self.cols < 2:
            raise ValueError("rows and cols must both be at least 2")
        if self.rows > 255 or self.cols > 255:
            raise ValueError("rows and cols must not exceed 255")
        if self.spacing_mm <= 0:
            raise ValueError("spacing_mm must be positive")
        if self.cell_pixels < 32:
            raise ValueError("cell_pixels must be at least 32")
        if self.margin_pixels < 0:
            raise ValueError("margin_pixels must not be negative")
        if not 1.0 <= self.marker_span_cells <= 3.0:
            raise ValueError("marker_span_cells must be in [1, 3]")
        if self.marker_style not in (
            "classic",
            "bullseye",
            "ring_target",
            "ring_anchor",
        ):
            raise ValueError(
                "marker_style must be classic, bullseye, ring_target, or ring_anchor"
            )
        if self.marker_style in ("ring_target", "ring_anchor"):
            if self.rows > 27 or self.cols > 27:
                raise ValueError("ring target boards support at most 27 rows and columns")
            expected = {
                (row, col)
                for row in range(self.rows)
                for col in range(self.cols)
            }
            if self.marker_style == "ring_anchor":
                expected -= set(ring_anchor_positions(self.rows, self.cols))
            if set(self.marker_positions) != expected:
                raise ValueError(
                    f"{self.marker_style} marker positions do not match the grid layout"
                )
            return

        half_span = self.marker_span_cells / 2.0
        seen = set()
        for row, col in self.marker_positions:
            if (row, col) in seen:
                raise ValueError(f"duplicate marker position {(row, col)}")
            seen.add((row, col))
            if not (half_span <= row <= self.rows - half_span):
                raise ValueError(f"marker row {row} is too close to the board edge")
            if not (half_span <= col <= self.cols - half_span):
                raise ValueError(f"marker col {col} is too close to the board edge")

        minimum_separation = self.marker_span_cells * 1.05
        for index, first in enumerate(self.marker_positions):
            for second in self.marker_positions[index + 1 :]:
                if max(abs(first[0] - second[0]), abs(first[1] - second[1])) < minimum_separation:
                    raise ValueError(f"markers {first} and {second} overlap")


def _render_marker(
    payload: MarkerPayload,
    size: int,
    style: str = "classic",
) -> np.ndarray:
    grid = encode_grid(payload, layout=style)
    finder_cells = FINDER_CELLS_BY_LAYOUT[style]
    marker = np.full((size, size), 255, dtype=np.uint8)
    pitch = size / GRID_SIZE
    # Keep data dots disconnected from the solid locator contours after
    # printing blur; decoding samples their central area rather than total ink.
    radius = max(1, round(pitch * 0.24))
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            if not grid[row, col]:
                continue
            x0, y0 = round(col * pitch), round(row * pitch)
            x1, y1 = round((col + 1) * pitch), round((row + 1) * pitch)
            if (row, col) in finder_cells:
                marker[y0:y1, x0:x1] = 0
            else:
                center = (
                    round((col + 0.5) * pitch),
                    round((row + 0.5) * pitch),
                )
                cv2.circle(marker, center, radius, 0, thickness=-1, lineType=cv2.LINE_AA)
    if style == "bullseye":
        center = (round(size / 2.0), round(size / 2.0))
        cv2.circle(marker, center, round(2.0 * pitch), 255, -1, cv2.LINE_AA)
        cv2.circle(marker, center, round(1.65 * pitch), 0, -1, cv2.LINE_AA)
        cv2.circle(marker, center, round(1.05 * pitch), 255, -1, cv2.LINE_AA)
        cv2.circle(marker, center, round(0.45 * pitch), 0, -1, cv2.LINE_AA)
    return marker


def ring_anchor_positions(rows: int, cols: int, stride: int = 4) -> Tuple[Tuple[int, int], ...]:
    if stride < 3:
        raise ValueError("ring anchor stride must be at least 3")
    return tuple(
        (row, col)
        for row in range(stride // 2, rows, stride)
        for col in range(stride // 2, cols, stride)
    )


def _render_locator_anchor(size: int) -> np.ndarray:
    """Render three isolated arcs with distinct angular widths."""
    anchor = np.full((size, size), 255, dtype=np.uint8)
    centre = (size // 2, size // 2)
    radius = round(size * ANCHOR_RADIUS_CELLS)
    thickness = max(2, round(size * ANCHOR_WIDTH_CELLS))
    for angle, width in ANCHOR_ARCS:
        cv2.ellipse(
            anchor, centre, (radius, radius), 0,
            angle - width / 2, angle + width / 2,
            0, thickness, cv2.LINE_AA,
        )
    return anchor


def _render_ring_target_board(config: BoardConfig) -> np.ndarray:
    height = (config.rows - 1) * config.cell_pixels + 2 * config.margin_pixels
    width = (config.cols - 1) * config.cell_pixels + 2 * config.margin_pixels
    image = np.full((height, width), 255, dtype=np.uint8)
    sector_angle = 360.0 / 16.0
    direction_marker = (
        0,
        0,
    )
    anchors = (
        set(ring_anchor_positions(config.rows, config.cols))
        if config.marker_style == "ring_anchor"
        else set()
    )
    for row, col in anchors:
        centre_x = config.margin_pixels + col * config.cell_pixels
        centre_y = config.margin_pixels + row * config.cell_pixels
        half = config.cell_pixels // 2
        anchor = _render_locator_anchor(config.cell_pixels)
        image[
            centre_y - half : centre_y - half + config.cell_pixels,
            centre_x - half : centre_x - half + config.cell_pixels,
        ] = anchor
    for row, col in config.marker_positions:
        centre = (
            config.margin_pixels + col * config.cell_pixels,
            config.margin_pixels + row * config.cell_pixels,
        )
        centre_scale = 0.20 if (row, col) == direction_marker else 0.13
        cv2.circle(
            image,
            centre,
            round(config.cell_pixels * centre_scale),
            0,
            -1,
            cv2.LINE_AA,
        )
        for index, bit in enumerate(encode_ring_bits(row, col)):
            if not bit:
                continue
            start = -90.0 + index * sector_angle
            end = -90.0 + (index + 1) * sector_angle
            cv2.ellipse(
                image,
                centre,
                (
                    round(config.cell_pixels * 0.30),
                    round(config.cell_pixels * 0.30),
                ),
                0,
                start,
                end,
                0,
                max(2, round(config.cell_pixels * 0.085)),
                cv2.LINE_AA,
            )
    return image


def generate_board(config: BoardConfig) -> np.ndarray:
    config.validate()
    if config.marker_style in ("ring_target", "ring_anchor"):
        return _render_ring_target_board(config)
    height = config.rows * config.cell_pixels + 2 * config.margin_pixels
    width = config.cols * config.cell_pixels + 2 * config.margin_pixels
    image = np.full((height, width), 255, dtype=np.uint8)
    margin = config.margin_pixels
    cell = config.cell_pixels
    for row in range(config.rows):
        for col in range(config.cols):
            if (row + col) % 2 == 0:
                y0, y1 = margin + row * cell, margin + (row + 1) * cell
                x0, x1 = margin + col * cell, margin + (col + 1) * cell
                image[y0:y1, x0:x1] = 0

    marker_size = round(config.marker_span_cells * cell)
    for row, col in config.marker_positions:
        marker = np.full((marker_size, marker_size), 255, dtype=np.uint8)
        data_size = round(marker_size * GRID_SIZE / (GRID_SIZE + 1))
        data = _render_marker(
            MarkerPayload(row=row, col=col, spacing_mm=config.spacing_mm),
            data_size,
            style=config.marker_style,
        )
        inset = (marker_size - data_size) // 2
        marker[inset : inset + data_size, inset : inset + data_size] = data
        center_x = margin + col * cell
        center_y = margin + row * cell
        x0 = center_x - marker_size // 2
        y0 = center_y - marker_size // 2
        image[y0 : y0 + marker_size, x0 : x0 + marker_size] = marker
    return image


def save_board(image: np.ndarray, output: Path) -> None:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    suffix = output.suffix.lower()
    if suffix == ".png":
        if not cv2.imwrite(str(output), image):
            raise OSError(f"failed to write {output}")
    elif suffix == ".pdf":
        Image.fromarray(image).convert("L").save(
            output, "PDF", resolution=300.0
        )
    else:
        raise ValueError("output extension must be .png or .pdf")


def save_metadata(config: BoardConfig, output: Path) -> None:
    data = asdict(config)
    data["marker_positions"] = [list(position) for position in config.marker_positions]
    if config.marker_style in ("ring_target", "ring_anchor"):
        data["direction_marker"] = [0, 0]
        data["ring_code"] = "16-bit rotation/mirror-invariant codebook"
    if config.marker_style == "ring_anchor":
        data["anchor_positions"] = [
            list(position)
            for position in ring_anchor_positions(config.rows, config.cols)
        ]
    Path(output).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_metadata(path: Path) -> BoardConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    config = BoardConfig(
        rows=int(data["rows"]),
        cols=int(data["cols"]),
        spacing_mm=float(data["spacing_mm"]),
        marker_positions=tuple(
            (int(row), int(col)) for row, col in data["marker_positions"]
        ),
        marker_style=data["marker_style"],
        cell_pixels=int(data.get("cell_pixels", 160)),
        margin_pixels=int(data.get("margin_pixels", 160)),
        marker_span_cells=float(data.get("marker_span_cells", 2.0)),
    )
    config.validate()
    return config


def choose_marker_positions(
    rows: int, cols: int, stride: int = 3
) -> Tuple[Tuple[int, int], ...]:
    if stride < 2:
        raise ValueError("stride must be at least 2")
    positions = []
    for row in range(1, rows):
        for col in range(1, cols):
            if (row - 1) % stride == 0 and (col - 1) % stride == 0:
                positions.append((row, col))
    return tuple(positions)
