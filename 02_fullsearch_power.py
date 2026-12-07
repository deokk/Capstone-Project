import argparse
from pathlib import Path

import numpy as np

from artifact_metadata import require_compatible_metadata, write_metadata
from communication import compute_capacity_for_powers
from experiment_config import DATA_DIR, INPUT_DIM, K, NOISE_POWER, POWER_CANDIDATES
from fullsearch import action_chunk, action_count


def generate_power_vectors(power_candidates, k):
    """Return all candidate^k combinations as rows of a (num_actions, k) array."""
    return action_chunk(0, action_count(k, power_candidates), k, power_candidates)


def batch_sum_capacity(H, power_vectors, noise_power):
    """Vectorized sum-capacity over every candidate power vector for one H."""
    return compute_capacity_for_powers(H, power_vectors, noise_power)


def process_dataset(input_path, output_path, power_vectors):
    H_rows = np.loadtxt(input_path)
    if H_rows.shape[1] != INPUT_DIM:
        raise ValueError(f"{input_path} must have {INPUT_DIM} columns.")

    n = H_rows.shape[0]
    labels = np.zeros((n, K + 1))

    print(f"Processing {input_path}: {n} samples")
    for i in range(n):
        H = H_rows[i].reshape(K, K)
        capacities = batch_sum_capacity(H, power_vectors, NOISE_POWER)
        best = int(np.argmax(capacities))
        labels[i, 0] = capacities[best]
        labels[i, 1:] = power_vectors[best]

        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n}")

    np.savetxt(output_path, labels)
    print(f"Saved {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate optimal power labels by full search.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory holding H_train.dat and H_test.dat; labels are written beside them.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    require_compatible_metadata(args.data_dir / "channel_metadata.json", "channel_data")
    power_vectors = generate_power_vectors(POWER_CANDIDATES, K)
    if not np.all(np.isin(power_vectors, POWER_CANDIDATES)):
        raise ValueError("Generated power vectors must use only the candidates.")

    process_dataset(args.data_dir / "H_train.dat", args.data_dir / "label_train.dat", power_vectors)
    process_dataset(args.data_dir / "H_test.dat", args.data_dir / "label_test.dat", power_vectors)
    write_metadata(
        args.data_dir / "label_metadata.json",
        "fullsearch_labels",
        {"power_vector_count": int(power_vectors.shape[0])},
    )


if __name__ == "__main__":
    main()
