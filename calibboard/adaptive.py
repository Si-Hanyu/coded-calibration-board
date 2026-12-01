from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence, Tuple


@dataclass(frozen=True)
class CameraRequirement:
    name: str
    fov_width_mm: float
    image_width_px: int
    minimum_markers: int
    minimum_marker_pixels: int = 64


@dataclass(frozen=True)
class CameraRegion:
    name: str
    row_start: int
    row_end: int
    col_start: int
    col_end: int
    marker_positions: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class AdaptiveBoardPlan:
    rows: int
    cols: int
    spacing_mm: float
    regions: Tuple[CameraRegion, ...]


def plan_adaptive_board(
    cameras: Sequence[CameraRequirement],
    marker_span_cells: float = 2.0,
    marker_stride: int = 3,
) -> AdaptiveBoardPlan:
    """Lay camera regions side-by-side in one globally indexed board."""
    if not cameras:
        raise ValueError("at least one camera requirement is needed")
    if marker_stride < 2:
        raise ValueError("marker_stride must be at least 2")
    for camera in cameras:
        if (
            camera.fov_width_mm <= 0
            or camera.image_width_px <= 0
            or camera.minimum_markers <= 0
        ):
            raise ValueError("camera dimensions and minimum_markers must be positive")

    spacing = max(
        camera.fov_width_mm
        / camera.image_width_px
        * camera.minimum_marker_pixels
        / marker_span_cells
        for camera in cameras
    )
    region_specs = []
    max_rows = 0
    for camera in cameras:
        marker_cols = math.ceil(math.sqrt(camera.minimum_markers))
        marker_rows = math.ceil(camera.minimum_markers / marker_cols)
        rows = marker_rows * marker_stride + 2
        cols = marker_cols * marker_stride + 2
        max_rows = max(max_rows, rows)
        region_specs.append((camera, rows, cols, marker_rows, marker_cols))

    regions = []
    col_offset = 0
    for camera, rows, cols, marker_rows, marker_cols in region_specs:
        positions = []
        for marker_row in range(marker_rows):
            for marker_col in range(marker_cols):
                if len(positions) == camera.minimum_markers:
                    break
                positions.append(
                    (
                        1 + marker_row * marker_stride,
                        col_offset + 1 + marker_col * marker_stride,
                    )
                )
        regions.append(
            CameraRegion(
                name=camera.name,
                row_start=0,
                row_end=rows,
                col_start=col_offset,
                col_end=col_offset + cols,
                marker_positions=tuple(positions),
            )
        )
        col_offset += cols
    return AdaptiveBoardPlan(
        rows=max_rows,
        cols=col_offset,
        spacing_mm=spacing,
        regions=tuple(regions),
    )
