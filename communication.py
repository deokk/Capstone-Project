"""Shared communication-system calculations used by every method."""

import numpy as np


def compute_sinr(H, P, noise_power):
    """Compute one SINR value per router-device link.

    H[k, m] is already the power gain from router m to device k, so H is
    multiplied by transmit power directly and is never squared.
    """
    H = np.asarray(H)
    P = np.asarray(P)
    if H.shape != (P.size, P.size):
        raise ValueError(f"H shape {H.shape} does not match {P.size} power values.")

    desired_signal = P * np.diag(H)
    received_power = H.dot(P)
    interference = received_power - desired_signal
    sinr = desired_signal / (noise_power + interference)

    if np.any(sinr < -1e-10):
        raise ValueError("SINR contains negative values.")
    if not np.all(np.isfinite(sinr)):
        raise ValueError("SINR contains non-finite values.")
    return np.maximum(sinr, 0.0)


def compute_rates(H, P, noise_power):
    """Return log2(1 + SINR) for every paired link."""
    return np.log2(1.0 + compute_sinr(H, P, noise_power))


def compute_sum_capacity(H, P, noise_power):
    """Return network sum capacity for one channel and power vector."""
    capacity = np.sum(compute_rates(H, P, noise_power))
    if not np.isfinite(capacity):
        raise ValueError("Capacity is not finite.")
    return float(capacity)


def compute_capacity_for_powers(H, power_vectors, noise_power):
    """Sum capacity of many power vectors on one channel matrix.

    H[k, m] is the power gain from router m to device k, so the signal at
    device k is P_k * H[k, k] and the interference is the rest of the row.
    Used by exhaustive search, which scores every candidate vector against the
    same channel.
    """
    H = np.asarray(H)
    power_vectors = np.asarray(power_vectors)
    if power_vectors.shape[1] != H.shape[0]:
        raise ValueError(f"Power vectors must have {H.shape[0]} columns.")

    desired = power_vectors * np.diag(H)[np.newaxis, :]
    interference = power_vectors.dot(H.T) - desired
    sinr = desired / (noise_power + interference)

    if np.any(sinr < -1e-10):
        raise ValueError("SINR contains negative values.")

    capacities = np.log2(1.0 + np.maximum(sinr, 0.0)).sum(axis=1)
    if not np.all(np.isfinite(capacities)):
        raise ValueError("Capacity contains non-finite values.")
    return capacities


def compute_sample_capacities(H_rows, power_rows, k, noise_power):
    """Vectorized sum capacity for matching flattened H and power rows."""
    H = np.asarray(H_rows).reshape(-1, k, k)
    P = np.asarray(power_rows)
    if P.shape != (H.shape[0], k):
        raise ValueError(f"Expected power shape {(H.shape[0], k)}, got {P.shape}.")

    desired = P * np.diagonal(H, axis1=1, axis2=2)
    received = np.einsum("nkm,nm->nk", H, P)
    interference = received - desired
    sinr = desired / (noise_power + interference)
    if np.any(sinr < -1e-10) or not np.all(np.isfinite(sinr)):
        raise ValueError("Batch SINR contains invalid values.")
    return np.log2(1.0 + np.maximum(sinr, 0.0)).sum(axis=1)

