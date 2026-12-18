import numpy as np
import pytest

from humodiff.evaluation.subspace_analysis import (
    StateProjection, decompose, output_basis, projected_reverse_interval, projection_components,
)


def test_thin_svd_rank_and_affine_bias_population_floor():
    weight = [[1, 2], [0, 0], [0, 0]]
    bias = np.array([0.3, 2., 0.])
    basis, rank = output_basis(weight, bias)
    assert basis.shape == (3, 1) and rank["rank"] == 1
    assert rank["max_theoretical_rank"] == 2
    assert rank["population_affine_mse_floor"] == pytest.approx((2 + 4) / 3)
    inside, outside = decompose(np.array([2., 3., 4.]), basis)
    np.testing.assert_allclose(inside, [2, 0, 0])
    np.testing.assert_allclose(outside, [0, 3, 4])
    assert np.dot(inside, outside) == pytest.approx(0)


def test_affine_constraint_and_irreducible_error_decompose_exactly():
    bias = np.array([1.0, -2.0, 0.5])
    basis, _ = output_basis(np.array([[2.], [0.], [0.]]), bias)
    epsilon = np.array([[2., 0., 2.], [-1., 1.5, 3.]])
    predicted = np.array([[1.5, -2., 0.5], [0.5, -2., 0.5]])
    components = projection_components(epsilon, predicted, bias, basis)
    np.testing.assert_allclose(components["leakage"], 0)
    np.testing.assert_allclose(components["residual"], components["floor"] + components["inside_error"])
    assert np.mean(components["residual"] ** 2) == pytest.approx(
        np.mean(components["floor"] ** 2) + np.mean(components["inside_error"] ** 2)
    )


def test_projected_reverse_recurrence_retains_state_bias_and_noise_terms():
    basis, _ = output_basis([[1.0], [0.0]], [0.0, 2.0])
    current = np.array([3.0, 4.0])
    bias = np.array([0.0, 2.0])
    innovation = np.array([1.0, -0.25])
    state, affine, noise = projected_reverse_interval(current, bias, innovation, basis, 1.2, -0.3)
    np.testing.assert_allclose(state, [0, 4.8])
    np.testing.assert_allclose(affine, [0, -0.6])
    np.testing.assert_allclose(noise, [0, -0.25])
    np.testing.assert_allclose(state + affine + noise, [0, 3.95])


def test_project_state_blocks_preserve_timestep_order_and_only_keep_scalars():
    basis, _ = output_basis([[1.0], [0.0]], [0.0, 0.0])
    observer = StateProjection(basis, block=2)
    observer.observe(2, [3., 4.])
    observer.observe(1, [0., 2.])
    observer.observe(0, [1., 0.])
    observer.flush()
    assert [row["t"] for row in observer.rows] == [2, 1, 0]
    assert [row["outside_energy_ratio"] for row in observer.rows] == pytest.approx([0.64, 1, 0])
    assert observer.pending == []
