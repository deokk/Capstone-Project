import numpy as np

from communication import compute_sample_capacities, compute_sinr, compute_sum_capacity


def test_sinr_uses_power_gain_directly():
    H = np.array([[0.5, 0.1], [0.2, 0.4]])
    P = np.array([1.0, 0.5])
    noise = 0.01

    expected = np.array([
        1.0 * 0.5 / (noise + 0.5 * 0.1),
        0.5 * 0.4 / (noise + 1.0 * 0.2),
    ])
    np.testing.assert_allclose(compute_sinr(H, P, noise), expected)


def test_all_off_has_zero_capacity():
    H = np.eye(3)
    assert compute_sum_capacity(H, np.zeros(3), 1e-6) == 0.0


def test_batch_capacity_matches_scalar_capacity():
    H = np.array(
        [
            [[0.5, 0.1], [0.2, 0.4]],
            [[0.3, 0.05], [0.04, 0.6]],
        ]
    )
    P = np.array([[1.0, 0.5], [0.25, 1.0]])
    expected = np.array([compute_sum_capacity(H[i], P[i], 0.01) for i in range(2)])
    actual = compute_sample_capacities(H.reshape(2, -1), P, 2, 0.01)
    np.testing.assert_allclose(actual, expected)

