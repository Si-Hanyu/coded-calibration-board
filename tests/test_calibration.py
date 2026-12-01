import numpy as np

from calibboard.calibration import fit_calibration, transform_points


def test_projective_fit_recovers_mapping_with_outlier():
    physical = np.array(
        [[x, y] for y in range(4) for x in range(5)], dtype=np.float64
    )
    physical *= 10.0
    physical_to_pixel = np.array(
        [[8.0, 0.4, 100.0], [-0.2, 7.5, 80.0], [0.001, -0.0005, 1.0]]
    )
    pixels = transform_points(physical_to_pixel, physical)
    pixels[3] += [35.0, -25.0]
    result = fit_calibration(pixels, physical, weight="tukey")
    recovered = transform_points(result.matrix, pixels)
    errors = np.linalg.norm(recovered - physical, axis=1)
    assert np.median(errors) < 1e-5
    assert not result.inlier_mask[3]


def test_affine_and_similarity_modes():
    source = np.array([[0, 0], [1, 0], [0, 1], [2, 2]], dtype=float)
    target = np.array([[5, 7], [7, 8], [4, 9], [7, 13]], dtype=float)
    affine = fit_calibration(source, target, mode="affine", weight="least_squares")
    assert np.allclose(transform_points(affine.matrix, source), target)

    angle = np.deg2rad(20)
    similarity_matrix = np.array(
        [
            [2 * np.cos(angle), -2 * np.sin(angle), 4],
            [2 * np.sin(angle), 2 * np.cos(angle), -3],
            [0, 0, 1],
        ]
    )
    similarity_target = transform_points(similarity_matrix, source)
    similarity = fit_calibration(
        source, similarity_target, mode="similarity", weight="least_squares"
    )
    assert np.allclose(similarity.matrix, similarity_matrix)

