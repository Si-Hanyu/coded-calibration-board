from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, permutations
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .ring_codec import decode_ring_bits
from .ring_anchor import ANCHOR_ARCS, ANCHOR_RADIUS_CELLS, ANCHOR_WIDTH_CELLS
from .codec import (
    ALL_FINDER_CELLS,
    FINDER_LAYOUTS,
    GRID_SIZE,
    DecodeError,
    MarkerPayload,
    decode_grid,
)


@dataclass(frozen=True)
class DecodedMarker:
    payload: MarkerPayload
    image_xy: Tuple[float, float]
    corners: np.ndarray
    rotation: int
    mirrored: bool
    center_method: str = "geometry"

    @property
    def board_xy(self) -> Tuple[float, float]:
        return self.payload.physical_xy


@dataclass(frozen=True)
class CoordinatePair:
    physical_xy: Tuple[float, float]
    image_xy: Tuple[float, float]
    row: int
    col: int
    encoded: bool


class DecodeCancelled(RuntimeError):
    """Raised when an image decode is cancelled by the caller."""


def sample_grid(
    rectified: np.ndarray,
    data_threshold: float = 0.20,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
) -> np.ndarray:
    gray = rectified
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.shape[0] != gray.shape[1]:
        raise ValueError("rectified marker must be square")
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    pitch = gray.shape[0] / GRID_SIZE
    result = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            radius = 0.16 if (row, col) not in ALL_FINDER_CELLS else 0.35
            centre_x = (
                (col + 0.5 - GRID_SIZE / 2.0) * scale
                + GRID_SIZE / 2.0
                + offset_xy[0]
            )
            centre_y = (
                (row + 0.5 - GRID_SIZE / 2.0) * scale
                + GRID_SIZE / 2.0
                + offset_xy[1]
            )
            x0 = max(0, round((centre_x - radius) * pitch))
            x1 = min(binary.shape[1], round((centre_x + radius) * pitch))
            y0 = max(0, round((centre_y - radius) * pitch))
            y1 = min(binary.shape[0], round((centre_y + radius) * pitch))
            threshold = (
                0.5 * 255
                if (row, col) in ALL_FINDER_CELLS
                else data_threshold * 255
            )
            result[row, col] = np.mean(binary[y0:y1, x0:x1]) > threshold
    return result


def decode_rectified(
    rectified: np.ndarray,
    use_fallback: bool = True,
) -> Tuple[MarkerPayload, int, bool]:
    last_error = None
    # Small markers are sensitive to sub-cell homography error. Trying two
    # more permissive ink thresholds lets RS recover those shifted samples.
    for threshold in (0.20, 0.10, 0.05):
        try:
            return decode_grid(sample_grid(rectified, threshold))
        except DecodeError as exc:
            last_error = exc
    if not use_fallback:
        raise DecodeError("marker data could not be corrected") from last_error
    # Contour appendages tend to underestimate the marker boundary. Only
    # after the fast path fails, contract the sampling grid and test small
    # sub-cell offsets around that estimate.
    for offset_xy in (
        (-0.15, -0.15),
        (-0.15, 0.0),
        (-0.15, 0.15),
        (0.0, -0.15),
        (0.0, 0.15),
        (0.15, -0.15),
        (0.15, 0.0),
        (0.15, 0.15),
    ):
        for threshold in (0.20, 0.10, 0.05):
            try:
                return decode_grid(
                    sample_grid(
                        rectified,
                        threshold,
                        offset_xy=offset_xy,
                        scale=0.97,
                    )
                )
            except DecodeError as exc:
                last_error = exc
    raise DecodeError("marker data could not be corrected") from last_error


def refine_bullseye_center(rectified: np.ndarray) -> Optional[np.ndarray]:
    gray = rectified
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if height != width:
        return None
    pitch = width / GRID_SIZE
    nominal = np.array([width / 2.0, height / 2.0], dtype=np.float64)
    yy, xx = np.mgrid[0:height, 0:width]
    nominal_radius = np.hypot(xx - nominal[0], yy - nominal[1])
    core_search = nominal_radius <= 0.75 * pitch
    weights = np.clip(170.0 - gray.astype(np.float64), 0.0, None) * core_search
    weight_sum = float(weights.sum())
    if weight_sum < 5.0 * pitch:
        return None
    centre = np.array(
        [(weights * xx).sum() / weight_sum, (weights * yy).sum() / weight_sum]
    )
    radius = np.hypot(xx - centre[0], yy - centre[1])

    def mean_between(inner: float, outer: float) -> float:
        mask = (radius >= inner * pitch) & (radius < outer * pitch)
        return float(np.mean(gray[mask]))

    core_mean = mean_between(0.0, 0.50)
    inner_white_mean = mean_between(0.65, 0.95)
    ring_mean = mean_between(1.20, 1.55)
    outer_white_mean = mean_between(1.80, 2.15)
    if not (
        core_mean < 135
        and inner_white_mean > 165
        and ring_mean < 145
        and outer_white_mean > 160
    ):
        return None
    return centre.astype(np.float32)


def _ring_target_candidates(
    gray: np.ndarray,
) -> List[Tuple[np.ndarray, Tuple[float, float], float]]:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(
        binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 20 or len(contour) < 5:
            continue
        ellipse = cv2.fitEllipse(contour)
        ellipse_width, ellipse_height = ellipse[1]
        if min(ellipse_width, ellipse_height) < 5:
            continue
        ratio = max(ellipse_width, ellipse_height) / min(
            ellipse_width, ellipse_height
        )
        ellipse_area = np.pi * ellipse_width * ellipse_height / 4.0
        fill = area / max(ellipse_area, 1.0)
        if ratio > 1.8 or not 0.82 <= fill <= 1.25:
            continue
        centre = np.array(ellipse[0], dtype=np.float32)
        size = float(np.sqrt(ellipse_width * ellipse_height))
        if any(
            np.linalg.norm(centre - existing[0])
            < 0.35
            * max(size, np.sqrt(existing[1][0] * existing[1][1]))
            for existing in candidates
        ):
            continue
        candidates.append(
            (
                centre,
                (float(ellipse_width), float(ellipse_height)),
                float(ellipse[2]),
            )
        )
    return candidates


def _rectify_ring_target(
    gray: np.ndarray,
    centre: np.ndarray,
    axes: Tuple[float, float],
    angle_deg: float,
    centre_scale: float,
    size: int = 192,
) -> Tuple[np.ndarray, np.ndarray]:
    target_centre = np.array([size / 2.0, size / 2.0], dtype=np.float32)
    target_radius = size * centre_scale
    angle = np.deg2rad(angle_deg)
    axis_x = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
    axis_y = np.array([-np.sin(angle), np.cos(angle)], dtype=np.float32)
    source = np.array(
        [
            centre,
            centre + axis_x * (axes[0] / 2.0),
            centre + axis_y * (axes[1] / 2.0),
        ],
        dtype=np.float32,
    )
    target = np.array(
        [
            target_centre,
            target_centre + [target_radius, 0],
            target_centre + [0, target_radius],
        ],
        dtype=np.float32,
    )
    transform = cv2.getAffineTransform(source, target)
    inverse = cv2.getAffineTransform(target, source)
    rectified = cv2.warpAffine(
        gray,
        transform,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return rectified, inverse


def _sample_ring_code(
    rectified: np.ndarray,
    phase_angle: float,
    threshold: float,
) -> np.ndarray:
    size = rectified.shape[0]
    centre = size / 2.0
    bits = np.zeros(16, dtype=np.uint8)
    for index in range(16):
        centre_angle = phase_angle + (index + 0.5) * 22.5
        values = []
        for angular_offset in (-6.0, -3.0, 0.0, 3.0, 6.0):
            angle = np.deg2rad(centre_angle + angular_offset)
            for radial_offset in (-0.035, -0.017, 0.0, 0.017, 0.035):
                radius = size * (0.30 + radial_offset)
                x = int(round(centre + radius * np.cos(angle)))
                y = int(round(centre + radius * np.sin(angle)))
                if 0 <= x < size and 0 <= y < size:
                    values.append(int(rectified[y, x]))
        bits[index] = float(np.mean(values)) < threshold
    return bits


def decode_ring_targets(
    image: np.ndarray,
    spacing_mm: float,
    board_rows: Optional[int] = None,
    board_cols: Optional[int] = None,
    anchor_positions: Sequence[Tuple[int, int]] = (),
    cancelled: Optional[Callable[[], bool]] = None,
) -> List[DecodedMarker]:
    if spacing_mm <= 0:
        raise ValueError("ring target spacing must be positive")
    gray = image
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    decoded = []
    candidates = _ring_target_candidates(gray)
    if not candidates:
        return []
    sizes = np.array(
        [np.sqrt(axes[0] * axes[1]) for _, axes, _ in candidates]
    )
    median_size = float(np.median(sizes))
    canonical_corners = np.array(
        [[0, 0], [192, 0], [192, 192], [0, 192]],
        dtype=np.float32,
    )
    for (centre, axes, angle), candidate_size in zip(candidates, sizes):
        if cancelled is not None and cancelled():
            raise DecodeCancelled("decoding cancelled")
        is_direction = candidate_size > 1.30 * median_size
        centre_scale = 0.20 if is_direction else 0.13
        method = (
            "ring_circle_direction" if is_direction else "ring_circle"
        )
        rectified, inverse = _rectify_ring_target(
            gray, centre, axes, angle, centre_scale
        )
        otsu_threshold, _ = cv2.threshold(
            rectified,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        found = None
        for phase in np.linspace(0.0, 22.5, 8, endpoint=False):
            for threshold in (
                max(16.0, otsu_threshold - 30.0),
                otsu_threshold,
                min(240.0, otsu_threshold + 30.0),
            ):
                bits = _sample_ring_code(
                    rectified,
                    phase,
                    threshold,
                )
                try:
                    row, col, rotation, mirrored, corrected = (
                        decode_ring_bits(bits)
                    )
                except DecodeError:
                    continue
                if board_rows is not None and row >= board_rows:
                    continue
                if board_cols is not None and col >= board_cols:
                    continue
                found = (
                    MarkerPayload(row, col, spacing_mm),
                    inverse,
                    method,
                    mirrored,
                    rotation,
                    corrected,
                )
                break
            if found is not None:
                break
        if found is None:
            continue
        payload, inverse, method, mirrored, rotation, _ = found
        corners = cv2.transform(
            canonical_corners[None, :, :], inverse
        )[0]
        decoded.append(
            DecodedMarker(
                payload=payload,
                image_xy=(float(centre[0]), float(centre[1])),
                corners=corners,
                rotation=rotation,
                mirrored=mirrored,
                center_method=method,
            )
        )
    if (
        board_rows is not None
        and board_cols is not None
        and len(decoded) >= 4
    ):
        decoded = _enforce_ring_grid_consistency(
            decoded,
            board_rows,
            board_cols,
        )
    if anchor_positions and decoded:
        decoded = _refine_ring_centres_from_anchors(
            gray,
            decoded,
            anchor_positions,
        )
    unique = {}
    for marker in decoded:
        unique.setdefault((marker.payload.row, marker.payload.col), marker)
    markers = list(unique.values())
    if board_rows is None or board_cols is None:
        markers = _filter_ring_grid_inliers(markers)
    return markers


def _three_arc_anchor_homography(
    gray: np.ndarray,
    predicted_corners: np.ndarray,
) -> Optional[np.ndarray]:
    """Validate the arc signature and fit the nine known arc points."""
    patch_corners = np.array(
        [[0, 0], [191, 0], [191, 191], [0, 191]], dtype=np.float32
    )
    patch_to_image = cv2.getPerspectiveTransform(
        patch_corners, predicted_corners.astype(np.float32)
    )
    patch = cv2.warpPerspective(
        gray, np.linalg.inv(patch_to_image), (192, 192),
        borderMode=cv2.BORDER_CONSTANT, borderValue=255,
    )
    angles = np.arange(360)
    radians = np.deg2rad(angles)
    centre = 95.5
    radii = 191 * (ANCHOR_RADIUS_CELLS + np.array([-0.017, 0.0, 0.017]))
    xx = np.rint(centre + radii[:, None] * np.cos(radians)).astype(np.int32)
    yy = np.rint(centre + radii[:, None] * np.sin(radians)).astype(np.int32)
    ink = np.mean(patch[yy, xx] < 145, axis=0) >= 2 / 3
    starts = np.flatnonzero(ink & ~np.roll(ink, 1))
    ends = np.flatnonzero(ink & ~np.roll(ink, -1))
    if len(starts) != 3 or len(ends) != 3:
        return None
    runs = []
    for start in starts:
        end = int(ends[np.argmin((ends - start) % 360)])
        width = (end - int(start)) % 360 + 1
        runs.append((float((start + (width - 1) / 2) % 360), width))
    measurements = []
    cap_angle = np.rad2deg(ANCHOR_WIDTH_CELLS / ANCHOR_RADIUS_CELLS)
    for nominal_angle, nominal_width in ANCHOR_ARCS:
        closest = min(
            runs, key=lambda run: abs((run[0] - nominal_angle + 180) % 360 - 180)
        )
        if abs((closest[0] - nominal_angle + 180) % 360 - 180) > 12:
            return None
        if abs(closest[1] - (nominal_width + cap_angle)) > 9:
            return None
        measurements.append(closest)
    if len(set(measurements)) != 3:
        return None
    if not (measurements[1][1] < measurements[0][1] < measurements[2][1]):
        return None
    canonical = []
    observed = []
    for (nominal_angle, width), (measured_angle, measured_width) in zip(
        ANCHOR_ARCS, measurements
    ):
        for offset in (-0.35, 0.0, 0.35):
            nominal = np.deg2rad(nominal_angle + offset * width)
            measured = np.deg2rad(
                measured_angle + offset * (measured_width - cap_angle)
            )
            canonical.append([
                ANCHOR_RADIUS_CELLS * np.cos(nominal),
                ANCHOR_RADIUS_CELLS * np.sin(nominal),
            ])
            observed.append([
                centre + 191 * ANCHOR_RADIUS_CELLS * np.cos(measured),
                centre + 191 * ANCHOR_RADIUS_CELLS * np.sin(measured),
            ])
    source = np.asarray(canonical, dtype=np.float32)
    target = cv2.perspectiveTransform(
        np.asarray(observed, dtype=np.float32)[None, :, :], patch_to_image
    )[0]
    homography, _ = cv2.findHomography(source, target, method=0)
    if homography is None:
        return None
    fitted = cv2.perspectiveTransform(source[None, :, :], homography)[0]
    if np.max(np.linalg.norm(fitted - target, axis=1)) > 2.0:
        return None
    return homography


def _refine_ring_centres_from_anchors(
    gray: np.ndarray,
    markers: Sequence[DecodedMarker],
    anchor_positions: Sequence[Tuple[int, int]],
) -> List[DecodedMarker]:
    """Use the sparse three-arc direction signatures to rectify nearby circles."""
    if len(markers) < 4:
        return list(markers)
    index_points = np.asarray(
        [[marker.payload.col, marker.payload.row] for marker in markers],
        dtype=np.float32,
    )
    image_points = np.asarray(
        [marker.image_xy for marker in markers], dtype=np.float32
    )
    grid_to_image, inliers = cv2.findHomography(
        index_points,
        image_points,
        cv2.RANSAC,
        3.0,
    )
    if grid_to_image is None or inliers is None or np.count_nonzero(inliers) < 4:
        return list(markers)
    assigned = {}
    canonical_anchor = np.asarray(
        [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        dtype=np.float32,
    )
    for row, col in anchor_positions:
        grid_corners = canonical_anchor + (col, row)
        predicted_corners = cv2.perspectiveTransform(
            grid_corners[None, :, :], grid_to_image
        )[0]
        arc_homography = _three_arc_anchor_homography(gray, predicted_corners)
        if arc_homography is not None:
            grid_homography = cv2.getPerspectiveTransform(
                canonical_anchor, predicted_corners.astype(np.float32)
            )
            grid_homography /= grid_homography[2, 2]
            # The three short arcs constrain orientation well, but their
            # endpoints weakly constrain perspective away from the anchor.
            assigned[(row, col)] = 0.9 * grid_homography + 0.1 * arc_homography
    if not assigned:
        return list(markers)

    corrected = []
    canonical_patch = np.asarray(
        [[0, 0], [191, 0], [191, 191], [0, 191]], dtype=np.float32
    )
    for marker in markers:
        nearest_anchor = min(
            assigned,
            key=lambda position: (
                (marker.payload.row - position[0]) ** 2
                + (marker.payload.col - position[1]) ** 2
            ),
        )
        delta_x = marker.payload.col - nearest_anchor[1]
        delta_y = marker.payload.row - nearest_anchor[0]
        if max(abs(delta_x), abs(delta_y)) > 2:
            corrected.append(marker)
            continue
        local_to_image = assigned[nearest_anchor]
        local_patch = np.asarray(
            [
                [delta_x - 0.5, delta_y - 0.5],
                [delta_x + 0.5, delta_y - 0.5],
                [delta_x + 0.5, delta_y + 0.5],
                [delta_x - 0.5, delta_y + 0.5],
            ],
            dtype=np.float32,
        )
        image_patch = cv2.perspectiveTransform(
            local_patch[None, :, :], local_to_image
        )[0]
        image_to_patch = cv2.getPerspectiveTransform(image_patch, canonical_patch)
        patch = cv2.warpPerspective(
            gray,
            image_to_patch,
            (192, 192),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        _, binary = cv2.threshold(
            patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        contours, _ = cv2.findContours(
            binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
        )
        centre = np.array([96.0, 96.0])
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 300 or len(contour) < 5:
                continue
            if cv2.pointPolygonTest(contour, (96.0, 96.0), False) < 0:
                continue
            ellipse = cv2.fitEllipse(contour)
            point = np.asarray(ellipse[0])
            if np.linalg.norm(point - centre) > 12:
                continue
            candidates.append((area, point))
        if not candidates:
            corrected.append(marker)
            continue
        _, patch_centre = max(candidates, key=lambda item: item[0])
        patch_to_image = cv2.getPerspectiveTransform(canonical_patch, image_patch)
        image_centre = cv2.perspectiveTransform(
            patch_centre.astype(np.float32).reshape(1, 1, 2),
            patch_to_image,
        )[0, 0]
        corrected.append(
            replace(
                marker,
                image_xy=(float(image_centre[0]), float(image_centre[1])),
                center_method=f"{marker.center_method}_anchor_corrected",
            )
        )
    return corrected


def _filter_ring_grid_inliers(
    markers: Sequence[DecodedMarker],
) -> List[DecodedMarker]:
    """Require unknown-size ring targets to form one coherent projective grid."""
    if len(markers) < 4:
        return []
    index_points = np.array(
        [[marker.payload.col, marker.payload.row] for marker in markers],
        dtype=np.float32,
    )
    image_points = np.array(
        [marker.image_xy for marker in markers],
        dtype=np.float32,
    )
    _, inliers = cv2.findHomography(
        index_points,
        image_points,
        cv2.RANSAC,
        3.0,
    )
    if inliers is None:
        return []
    mask = inliers.ravel().astype(bool)
    minimum_inliers = max(4, int(np.ceil(len(markers) * 0.60)))
    if np.count_nonzero(mask) < minimum_inliers:
        return []
    return [marker for marker, keep in zip(markers, mask) if keep]


def _enforce_ring_grid_consistency(
    markers: Sequence[DecodedMarker],
    board_rows: int,
    board_cols: int,
) -> List[DecodedMarker]:
    """Reject or repair identities inconsistent with the decoded point grid."""
    index_points = np.array(
        [[marker.payload.col, marker.payload.row] for marker in markers],
        dtype=np.float32,
    )
    image_points = np.array(
        [marker.image_xy for marker in markers],
        dtype=np.float32,
    )
    homography, inliers = cv2.findHomography(
        index_points,
        image_points,
        cv2.RANSAC,
        3.0,
    )
    if homography is None or inliers is None or np.count_nonzero(inliers) < 4:
        return list(markers)

    grid_indices = np.array(
        [
            [col, row]
            for row in range(board_rows)
            for col in range(board_cols)
        ],
        dtype=np.float32,
    )
    predicted = cv2.perspectiveTransform(
        grid_indices.reshape(-1, 1, 2),
        homography,
    ).reshape(-1, 2)

    neighbour_distances = []
    for row in range(board_rows):
        for col in range(board_cols):
            index = row * board_cols + col
            if col + 1 < board_cols:
                neighbour_distances.append(
                    np.linalg.norm(predicted[index + 1] - predicted[index])
                )
            if row + 1 < board_rows:
                neighbour_distances.append(
                    np.linalg.norm(
                        predicted[index + board_cols] - predicted[index]
                    )
                )
    if not neighbour_distances:
        return list(markers)
    assignment_limit = max(3.0, 0.35 * float(np.median(neighbour_distances)))

    proposals = []
    for marker_index, marker in enumerate(markers):
        distances = np.linalg.norm(
            predicted - np.asarray(marker.image_xy, dtype=np.float32),
            axis=1,
        )
        grid_index = int(np.argmin(distances))
        distance = float(distances[grid_index])
        if distance <= assignment_limit:
            proposals.append((distance, marker_index, grid_index))

    assigned_markers = set()
    assigned_grid = set()
    consistent = []
    for _, marker_index, grid_index in sorted(proposals):
        if marker_index in assigned_markers or grid_index in assigned_grid:
            continue
        assigned_markers.add(marker_index)
        assigned_grid.add(grid_index)
        marker = markers[marker_index]
        row, col = divmod(grid_index, board_cols)
        if (marker.payload.row, marker.payload.col) != (row, col):
            marker = replace(
                marker,
                payload=MarkerPayload(
                    row=row,
                    col=col,
                    spacing_mm=marker.payload.spacing_mm,
                ),
                center_method=marker.center_method + "_grid_corrected",
            )
        consistent.append(marker)
    return consistent


def _locator_candidates(binary: np.ndarray) -> List[Tuple[np.ndarray, float]]:
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    height, width = binary.shape
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 64 or area > height * width * 0.04:
            continue
        rectangle = cv2.minAreaRect(contour)
        box_width, box_height = rectangle[1]
        if min(box_width, box_height) < 4:
            continue
        ratio = max(box_width, box_height) / min(box_width, box_height)
        fill = area / max(box_width * box_height, 1.0)
        perimeter = cv2.arcLength(contour, True)
        vertices = len(cv2.approxPolyDP(contour, 0.03 * perimeter, True))
        if ratio <= 1.45 and fill >= 0.84 and 4 <= vertices <= 8:
            candidates.append((np.array(rectangle[0], dtype=np.float32), np.sqrt(area)))
    return candidates


def _merge_locator_candidates(
    candidate_sets: Sequence[Sequence[Tuple[np.ndarray, float]]],
) -> List[Tuple[np.ndarray, float]]:
    merged: List[Tuple[np.ndarray, float]] = []
    for candidates in candidate_sets:
        for centre, size in candidates:
            duplicate_index = next(
                (
                    index
                    for index, (existing_centre, existing_size) in enumerate(merged)
                    if np.linalg.norm(centre - existing_centre)
                    <= 0.15 * max(size, existing_size)
                    and 0.75 <= size / existing_size <= 1.34
                ),
                None,
            )
            if duplicate_index is None:
                merged.append((centre, size))
    return merged


def _prepare_locator_candidates(gray: np.ndarray) -> List[Tuple[np.ndarray, float]]:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    equalized = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(blurred)
    _, binary = cv2.threshold(
        equalized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    locator_binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )
    return _merge_locator_candidates(
        (
            _locator_candidates(locator_binary),
            _locator_candidates(binary),
        )
    )


def _order_group(
    points: np.ndarray,
    locator_size: float,
    signature_error: Optional[float] = None,
) -> Optional[Tuple[np.ndarray, float]]:
    best = None
    best_score = np.inf
    for origins in FINDER_LAYOUTS.values():
        model = np.array(
            [(col + 2.0, row + 2.0) for row, col in origins],
            dtype=np.float32,
        )
        model_distances = np.sort(
            [
                np.linalg.norm(model[i] - model[j])
                for i, j in combinations(range(4), 2)
            ]
        )
        model_distances /= model_distances[-1]
        observed_distances = np.sort(
            [
                np.linalg.norm(points[i] - points[j])
                for i, j in combinations(range(4), 2)
            ]
        )
        if observed_distances[-1] <= 0:
            continue
        observed_distances /= observed_distances[-1]
        model_signature_error = float(
            np.mean(np.abs(model_distances - observed_distances))
        )
        if model_signature_error > 0.08:
            continue
        canonical_corners = np.array(
            [[0, 0], [GRID_SIZE, 0], [GRID_SIZE, GRID_SIZE], [0, GRID_SIZE]],
            dtype=np.float32,
        )
        distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        inner_index = int(np.argmin(distances.sum(axis=1)))
        outer_indices = [index for index in range(4) if index != inner_index]
        outer_pairs = list(combinations(outer_indices, 2))
        diagonal_pair = max(outer_pairs, key=lambda pair: distances[pair])
        bottom_left_index = next(
            index for index in outer_indices if index not in diagonal_pair
        )
        first, second = diagonal_pair
        assignments = (
            (first, second, bottom_left_index, inner_index),
            (second, first, bottom_left_index, inner_index),
        )
        for order in assignments:
            ordered = points[np.array(order)]
            homography = cv2.getPerspectiveTransform(model, ordered)
            corners = cv2.perspectiveTransform(
                canonical_corners[None, :, :], homography
            )[0]
            edges = np.linalg.norm(
                np.roll(corners, -1, axis=0) - corners, axis=1
            )
            if np.min(edges) <= 1:
                continue
            edge_ratio = np.max(edges) / np.min(edges)
            area = abs(cv2.contourArea(corners))
            if edge_ratio > 3.0 or area <= 0:
                continue
            marker_scale = np.median(edges) / locator_size
            if not 2.8 <= marker_scale <= 5.8:
                continue
            diagonals = [
                np.linalg.norm(corners[0] - corners[2]),
                np.linalg.norm(corners[1] - corners[3]),
            ]
            score = (
                edge_ratio
                + abs(diagonals[0] / diagonals[1] - 1.0)
                + abs(np.log(marker_scale / 4.0))
                + model_signature_error
            )
            if score < best_score:
                best_score = score
                best = corners
    if best is None:
        return None
    return best, best_score


def detect_marker_quads(
    gray: np.ndarray,
    cancelled: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[float, str], None]] = None,
) -> List[np.ndarray]:
    if progress is not None:
        progress(0.05, "图像预处理")
    candidates = _prepare_locator_candidates(gray)
    if progress is not None:
        progress(0.15, f"定位块候选：{len(candidates)}")
    groups = {}
    if not candidates:
        return []
    centres = np.array([candidate[0] for candidate in candidates])
    sizes = np.array([candidate[1] for candidate in candidates])
    pair_distances = np.linalg.norm(
        centres[:, None, :] - centres[None, :, :],
        axis=2,
    )
    model_signatures = []
    for origins in FINDER_LAYOUTS.values():
        model = np.array(
            [(col + 2.0, row + 2.0) for row, col in origins],
            dtype=np.float32,
        )
        signature = np.sort(
            [
                np.linalg.norm(model[first] - model[second])
                for first, second in combinations(range(4), 2)
            ]
        )
        model_signatures.append(signature / signature[-1])
    for anchor_index, (anchor, anchor_size) in enumerate(candidates):
        if cancelled is not None and cancelled():
            raise DecodeCancelled("decoding cancelled")
        if progress is not None and anchor_index % 16 == 0:
            progress(
                0.15 + 0.55 * anchor_index / max(len(candidates), 1),
                "定位块分组",
            )
        size_ratios = sizes / anchor_size
        maximum_sizes = np.maximum(sizes, anchor_size)
        compatible = (
            (np.arange(len(candidates)) != anchor_index)
            & (size_ratios >= 0.70)
            & (size_ratios <= 1.45)
            & (pair_distances[anchor_index] >= anchor_size)
            & (pair_distances[anchor_index] <= 5.2 * maximum_sizes)
        )
        nearby = np.flatnonzero(compatible)
        nearby = nearby[
            np.argsort(pair_distances[anchor_index, nearby])
        ][:9]
        # Dense boards can place locator blocks from two neighbouring markers
        # inside the same radius. Keep enough neighbours so the true four
        # blocks are not displaced by closer blocks from the adjacent marker.
        for other_indices in combinations(nearby[:9], 3):
            indices = (anchor_index,) + tuple(other_indices)
            if anchor_index != min(indices):
                continue
            group_sizes = sizes[list(indices)]
            if np.max(group_sizes) / np.min(group_sizes) > 1.45:
                continue
            group_distances = np.sort(
                [
                    pair_distances[indices[first], indices[second]]
                    for first, second in combinations(range(4), 2)
                ]
            )
            if group_distances[-1] <= 0:
                continue
            observed_signature = group_distances / group_distances[-1]
            signature_error = min(
                float(np.mean(np.abs(signature - observed_signature)))
                for signature in model_signatures
            )
            if signature_error > 0.08:
                continue
            points = centres[list(indices)]
            locator_size = float(np.median(group_sizes))
            ordered = _order_group(
                points,
                locator_size,
                signature_error=signature_error,
            )
            if ordered is None:
                continue
            quad, score = ordered
            centre = quad.mean(axis=0)
            bucket_size = max(locator_size * 0.75, 8.0)
            key = (
                round(float(centre[0]) / bucket_size),
                round(float(centre[1]) / bucket_size),
                round(float(np.log2(locator_size)) * 2),
            )
            existing = groups.get(key)
            if existing is None or score < existing[0]:
                groups[key] = (score, quad)
    if progress is not None:
        progress(0.70, f"候选编码单元：{len(groups)}")
    return [item[1] for item in sorted(groups.values(), key=lambda item: item[0])]


def _point_in_any_quad(point: np.ndarray, quads: Sequence[np.ndarray]) -> bool:
    return any(
        cv2.pointPolygonTest(
            quad.astype(np.float32),
            (float(point[0]), float(point[1])),
            False,
        )
        >= 0
        for quad in quads
    )


def detect_partial_marker_quads(
    gray: np.ndarray,
    excluded_quads: Sequence[np.ndarray] = (),
    cancelled: Optional[Callable[[], bool]] = None,
    maximum_results: int = 64,
    layouts: Optional[Sequence[str]] = None,
) -> List[np.ndarray]:
    """Propose marker regions from three locators as a decode-only fallback."""
    candidates = _prepare_locator_candidates(gray)
    canonical_corners = np.array(
        [[0, 0], [GRID_SIZE, 0], [GRID_SIZE, GRID_SIZE], [0, GRID_SIZE]],
        dtype=np.float32,
    )
    model_subsets = []
    layout_names = tuple(layouts) if layouts is not None else tuple(FINDER_LAYOUTS)
    for layout_name in layout_names:
        origins = FINDER_LAYOUTS[layout_name]
        model = np.array(
            [(col + 2.0, row + 2.0) for row, col in origins],
            dtype=np.float32,
        )
        for model_indices in combinations(range(4), 3):
            model_points = model[list(model_indices)]
            distances = np.sort(
                [
                    np.linalg.norm(model_points[first] - model_points[second])
                    for first, second in combinations(range(3), 2)
                ]
            )
            model_subsets.append(
                (model_points, distances / max(float(distances[-1]), 1e-9))
            )

    groups = {}
    for anchor_index, (anchor, anchor_size) in enumerate(candidates):
        if cancelled is not None and cancelled():
            raise DecodeCancelled("decoding cancelled")
        nearby = [
            index
            for index, (centre, size) in enumerate(candidates)
            if index != anchor_index
            and 0.70 <= size / anchor_size <= 1.45
            and anchor_size <= np.linalg.norm(centre - anchor)
            <= 5.2 * max(size, anchor_size)
        ]
        nearby.sort(key=lambda index: np.linalg.norm(candidates[index][0] - anchor))
        for other_indices in combinations(nearby[:10], 2):
            indices = (anchor_index,) + other_indices
            if anchor_index != min(indices):
                continue
            points = np.array([candidates[index][0] for index in indices])
            locator_size = float(
                np.median([candidates[index][1] for index in indices])
            )
            observed_distances = np.sort(
                [
                    np.linalg.norm(points[first] - points[second])
                    for first, second in combinations(range(3), 2)
                ]
            )
            if observed_distances[-1] <= 0:
                continue
            observed_signature = observed_distances / observed_distances[-1]
            for model_points, model_signature in model_subsets:
                signature_error = float(
                    np.mean(np.abs(model_signature - observed_signature))
                )
                if signature_error > 0.10:
                    continue
                for order in permutations(range(3)):
                    transform = cv2.getAffineTransform(
                        model_points,
                        points[np.array(order)],
                    )
                    corners = cv2.transform(
                        canonical_corners[None, :, :],
                        transform,
                    )[0]
                    edges = np.linalg.norm(
                        np.roll(corners, -1, axis=0) - corners,
                        axis=1,
                    )
                    if np.min(edges) <= 1:
                        continue
                    edge_ratio = float(np.max(edges) / np.min(edges))
                    marker_scale = float(np.median(edges) / locator_size)
                    if edge_ratio > 2.2 or not 2.8 <= marker_scale <= 5.8:
                        continue
                    centre = corners.mean(axis=0)
                    if _point_in_any_quad(centre, excluded_quads):
                        continue
                    score = (
                        signature_error
                        + abs(np.log(marker_scale / 4.0))
                        + abs(edge_ratio - 1.0)
                    )
                    bucket_size = max(locator_size * 0.75, 8.0)
                    base_key = (
                        round(float(centre[0]) / bucket_size),
                        round(float(centre[1]) / bucket_size),
                        round(float(np.log2(locator_size)) * 2),
                    )
                    # Keep the two best hypotheses per spatial location.
                    for slot in range(2):
                        key = base_key + (slot,)
                        existing = groups.get(key)
                        if existing is None:
                            groups[key] = (score, corners)
                            break
                        if score < existing[0]:
                            groups[key] = (score, corners)
                            break
    ordered = sorted(groups.values(), key=lambda item: item[0])
    return [item[1] for item in ordered[:maximum_results]]


def decode_image(
    image: np.ndarray,
    rectified_size: int = 320,
    cancelled: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[float, str], None]] = None,
    use_partial_fallback: bool = False,
    expected_marker_count: Optional[int] = None,
    ring_spacing_mm: Optional[float] = None,
    ring_rows: Optional[int] = None,
    ring_cols: Optional[int] = None,
    ring_anchor_positions: Sequence[Tuple[int, int]] = (),
) -> List[DecodedMarker]:
    gray = image
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.ndim != 2:
        raise ValueError("image must be grayscale or BGR")
    if progress is not None:
        progress(0.02, "自动识别标定板类型")

    destination = np.array(
        [
            [0, 0],
            [rectified_size - 1, 0],
            [rectified_size - 1, rectified_size - 1],
            [0, rectified_size - 1],
        ],
        dtype=np.float32,
    )
    decoded = []
    quads = detect_marker_quads(
        gray,
        cancelled=cancelled,
        progress=progress,
    )
    def try_decode(
        candidates: Sequence[np.ndarray],
        fallback_limit: int,
        phase_start: float,
        phase_span: float,
        phase_name: str,
    ) -> None:
        for index, corners in enumerate(candidates):
            if cancelled is not None and cancelled():
                raise DecodeCancelled("decoding cancelled")
            if progress is not None:
                progress(
                    phase_start + phase_span * index / max(len(candidates), 1),
                    phase_name,
                )
            centre_guess = corners.mean(axis=0)
            if _point_in_any_quad(
                centre_guess, [marker.corners for marker in decoded]
            ):
                continue
            transform = cv2.getPerspectiveTransform(
                corners.astype(np.float32), destination
            )
            rectified = cv2.warpPerspective(
                gray, transform, (rectified_size, rectified_size)
            )
            try:
                payload, rotation, mirrored = decode_rectified(
                    rectified,
                    use_fallback=index < fallback_limit,
                )
            except DecodeError:
                continue
            bullseye_centre = refine_bullseye_center(rectified)
            if bullseye_centre is not None:
                inverse_transform = cv2.getPerspectiveTransform(
                    destination, corners.astype(np.float32)
                )
                centre = cv2.perspectiveTransform(
                    bullseye_centre.reshape(1, 1, 2),
                    inverse_transform,
                )[0, 0]
                center_method = "bullseye"
            else:
                centre = cv2.perspectiveTransform(
                    np.array(
                        [[[GRID_SIZE / 2, GRID_SIZE / 2]]],
                        dtype=np.float32,
                    ),
                    cv2.getPerspectiveTransform(
                        np.array(
                            [
                                [0, 0],
                                [GRID_SIZE, 0],
                                [GRID_SIZE, GRID_SIZE],
                                [0, GRID_SIZE],
                            ],
                            dtype=np.float32,
                        ),
                        corners.astype(np.float32),
                    ),
                )[0, 0]
                center_method = "geometry"
            decoded.append(
                DecodedMarker(
                    payload=payload,
                    image_xy=(float(centre[0]), float(centre[1])),
                    corners=corners,
                    rotation=rotation,
                    mirrored=mirrored,
                    center_method=center_method,
                )
            )

    try_decode(
        quads,
        fallback_limit=32,
        phase_start=0.70,
        phase_span=0.20 if use_partial_fallback else 0.29,
        phase_name="读取编码并进行 RS 纠错",
    )
    should_try_partial = use_partial_fallback and (
        expected_marker_count is None or len(decoded) < expected_marker_count
    )
    if should_try_partial:
        if cancelled is not None and cancelled():
            raise DecodeCancelled("decoding cancelled")
        if progress is not None:
            progress(0.90, "三定位块候选恢复")
        if decoded:
            partial_layouts = (
                ("bullseye",)
                if any(marker.center_method == "bullseye" for marker in decoded)
                else ("classic",)
            )
        else:
            partial_layouts = tuple(FINDER_LAYOUTS)
        partial_quads = detect_partial_marker_quads(
            gray,
            excluded_quads=[marker.corners for marker in decoded],
            cancelled=cancelled,
            layouts=partial_layouts,
        )
        try_decode(
            partial_quads,
            fallback_limit=0,
            phase_start=0.90,
            phase_span=0.09,
            phase_name="验证三定位块候选",
        )
    if not decoded:
        if progress is not None:
            progress(0.90, "尝试识别圆环靶标板")
        ring_markers = decode_ring_targets(
            gray,
            ring_spacing_mm if ring_spacing_mm is not None else 1.0,
            board_rows=ring_rows,
            board_cols=ring_cols,
            anchor_positions=ring_anchor_positions,
            cancelled=cancelled,
        )
        if ring_markers:
            if progress is not None:
                progress(1.0, "已识别圆环靶标板")
            return ring_markers
    unique = {}
    for marker in decoded:
        key = (marker.payload.row, marker.payload.col)
        unique.setdefault(key, marker)
    if progress is not None:
        progress(1.0, "解码完成")
    return list(unique.values())


def refine_checker_corners(
    image: np.ndarray,
    initial_points: np.ndarray,
    window: int = 5,
) -> np.ndarray:
    gray = image
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    points = np.asarray(initial_points, dtype=np.float32).reshape(-1, 1, 2).copy()
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        40,
        0.001,
    )
    cv2.cornerSubPix(gray, points, (window, window), (-1, -1), criteria)
    return points.reshape(-1, 2)


def marker_correspondences(
    markers: Sequence[DecodedMarker],
    board_rows: Optional[int] = None,
    board_cols: Optional[int] = None,
) -> List[CoordinatePair]:
    if (board_rows is None) != (board_cols is None):
        raise ValueError("board_rows and board_cols must be supplied together")
    if board_rows is not None and (board_rows < 1 or board_cols < 1):
        raise ValueError("board_rows and board_cols must be positive")
    return [
        CoordinatePair(
            physical_xy=(
                marker.payload.centered_physical_xy(board_rows, board_cols)
                if board_rows is not None
                else marker.board_xy
            ),
            image_xy=marker.image_xy,
            row=marker.payload.row,
            col=marker.payload.col,
            encoded=True,
        )
        for marker in markers
    ]


def ring_marker_correspondences(
    markers: Sequence[DecodedMarker],
    board_rows: Optional[int] = None,
    board_cols: Optional[int] = None,
) -> List[CoordinatePair]:
    if (board_rows is None) != (board_cols is None):
        raise ValueError("board_rows and board_cols must be supplied together")
    return [
        CoordinatePair(
            physical_xy=(
                (
                    (marker.payload.col - (board_cols - 1) / 2.0)
                    * marker.payload.spacing_mm,
                    (marker.payload.row - (board_rows - 1) / 2.0)
                    * marker.payload.spacing_mm,
                )
                if board_rows is not None
                else marker.board_xy
            ),
            image_xy=marker.image_xy,
            row=marker.payload.row,
            col=marker.payload.col,
            encoded=True,
        )
        for marker in markers
    ]


def build_correspondences(
    image: np.ndarray,
    markers: Sequence[DecodedMarker],
    board_rows: int,
    board_cols: int,
    refine_unencoded: bool = True,
) -> List[CoordinatePair]:
    """Associate decoded marker centres and visible checker intersections."""
    if board_rows < 1 or board_cols < 1:
        raise ValueError("board_rows and board_cols must be positive")
    if not markers:
        return []
    spacing_values = np.array([marker.payload.spacing_mm for marker in markers])
    if np.ptp(spacing_values) > 1e-6:
        raise ValueError("decoded markers disagree on board spacing")
    spacing = float(spacing_values[0])
    encoded_by_index = {
        (marker.payload.row, marker.payload.col): marker for marker in markers
    }
    pairs = marker_correspondences(markers, board_rows, board_cols)
    if not refine_unencoded or len(markers) < 4:
        return pairs

    index_points = np.array(
        [[marker.payload.col, marker.payload.row] for marker in markers],
        dtype=np.float32,
    )
    image_points = np.array([marker.image_xy for marker in markers], dtype=np.float32)
    homography, _ = cv2.findHomography(index_points, image_points, method=0)
    if homography is None:
        return pairs

    indexes = [
        (row, col)
        for row in range(board_rows + 1)
        for col in range(board_cols + 1)
        if (row, col) not in encoded_by_index
    ]
    projected = cv2.perspectiveTransform(
        np.array([[[col, row] for row, col in indexes]], dtype=np.float32),
        homography,
    )[0]
    height, width = image.shape[:2]
    valid = (
        (projected[:, 0] >= 6)
        & (projected[:, 0] < width - 6)
        & (projected[:, 1] >= 6)
        & (projected[:, 1] < height - 6)
    )
    valid_indexes = [index for index, keep in zip(indexes, valid) if keep]
    if not valid_indexes:
        return pairs
    refined = refine_checker_corners(image, projected[valid])
    for (row, col), point in zip(valid_indexes, refined):
        pairs.append(
            CoordinatePair(
                physical_xy=(
                    (col - board_cols / 2.0) * spacing,
                    (row - board_rows / 2.0) * spacing,
                ),
                image_xy=(float(point[0]), float(point[1])),
                row=row,
                col=col,
                encoded=False,
            )
        )
    return pairs
