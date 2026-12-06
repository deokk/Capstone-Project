"""
Check which experiment constants actually change the answer.

Several values in experiment_config.py were picked without a recorded reason.
Rather than invent one after the fact, this script measures how much each value
matters. A constant that barely moves the result needs no justification beyond
the measurement; a constant that moves it a lot has to be defended properly.

Three questions, in order of how much they turned out to matter:

  area size      scaling every distance by `a` scales H by a^-n, so signal and
                 interference shrink together and only the noise term survives
  noise power    is the system noise limited or interference limited?
  pathloss n     the one value that genuinely changes the regime

Also reports how often MIN_DISTANCE actually clamps, since it exists only to
keep 1/d^n finite.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np

from communication import compute_sample_capacities
from experiment_config import (
    AREA_SIZE,
    DATA_DIR,
    K,
    MIN_DISTANCE,
    NOISE_POWER,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RESULTS_DIR,
)


AREA_SCALES = (0.5, 1.0, 2.0, 4.0)
NOISE_POWERS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4)
PATHLOSS_EXPONENTS = (2.0, 2.5, 3.0, 3.5, 4.0)
FULLSEARCH_SAMPLES = 300


def load_distances():
    """Raw router-to-device distances, before the MIN_DISTANCE clamp."""
    positions = np.loadtxt(DATA_DIR / "positions_test.dat")
    routers = positions[:, : 2 * K].reshape(-1, K, 2)
    devices = positions[:, 2 * K :].reshape(-1, K, 2)
    return np.linalg.norm(devices[:, :, None, :] - routers[:, None, :, :], axis=-1)


def channel_gain(distances, pathloss_exponent, scale=1.0):
    return 1.0 / np.maximum(distances * scale, MIN_DISTANCE) ** pathloss_exponent


def split_signal_interference(H):
    diagonal = np.eye(K, dtype=bool)
    signal = H[:, diagonal].reshape(-1, K)
    interference = H[:, ~diagonal].reshape(-1, K, K - 1).sum(axis=2)
    return signal, interference


def full_search(H, noise_power):
    """Best power vector per sample, evaluated over every candidate combination."""
    actions = np.array(list(itertools.product(POWER_CANDIDATES, repeat=K)))
    received = np.einsum("nkm,am->nak", H, actions)
    wanted = np.einsum("nkm,am->nak", H * np.eye(K), actions)
    capacity = np.log2(1 + wanted / (noise_power + received - wanted)).sum(axis=2)
    best = capacity.argmax(axis=1)
    return actions[best], capacity[np.arange(len(H)), best]


def clamp_report(distances):
    clamped = distances < MIN_DISTANCE
    return {
        "links": int(distances.size),
        "clamped": int(clamped.sum()),
        "clamped_pct": float(clamped.mean() * 100),
        "min_distance_m": float(distances.min()),
    }


def area_rows(distances):
    rows = []
    for scale in AREA_SCALES:
        H = channel_gain(distances, PATHLOSS_EXPONENT, scale)
        all_max = np.full((len(H), K), POWER_CANDIDATES.max())
        capacity = compute_sample_capacities(H, all_max, K, NOISE_POWER)
        rows.append({"area_m": AREA_SIZE * scale, "allmax_capacity": float(capacity.mean())})
    return rows


def noise_rows(distances):
    H = channel_gain(distances, PATHLOSS_EXPONENT)
    signal, interference = split_signal_interference(H)
    rows = []
    for noise in NOISE_POWERS:
        rows.append(
            {
                "noise_power": noise,
                "median_snr_db": float(10 * np.log10(np.median(signal / noise))),
                "interference_over_noise": float(np.median(interference / noise)),
                "noise_share_pct": float(np.median(noise / (noise + interference)) * 100),
            }
        )
    return rows


def pathloss_rows(distances):
    subset = distances[:FULLSEARCH_SAMPLES]
    rows = []
    for exponent in PATHLOSS_EXPONENTS:
        H = channel_gain(subset, exponent)
        signal, interference = split_signal_interference(H)
        powers, capacity = full_search(H, NOISE_POWER)
        rows.append(
            {
                "pathloss_exponent": exponent,
                "median_sir_db": float(10 * np.log10(np.median(signal / interference))),
                "optimal_active": float((powers > 0).sum(axis=1).mean()),
                "optimal_capacity": float(capacity.mean()),
            }
        )
    return rows


def write_csv(path, rows):
    columns = list(rows[0])
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            f.write(",".join(f"{row[c]:.6g}" if isinstance(row[c], float) else str(row[c]) for c in columns) + "\n")
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True)

    distances = load_distances()

    clamp = clamp_report(distances)
    print(f"MIN_DISTANCE clamp: {clamp['clamped']}/{clamp['links']} links "
          f"({clamp['clamped_pct']:.4f}%), closest {clamp['min_distance_m']:.3f} m")

    areas = area_rows(distances)
    print("\narea scale (all-max capacity)")
    for row in areas:
        print(f"  {row['area_m']:>6.0f} m   {row['allmax_capacity']:.4f}")

    noises = noise_rows(distances)
    print("\nnoise power")
    for row in noises:
        print(f"  {row['noise_power']:>8.0e}  median SNR {row['median_snr_db']:>6.1f} dB   "
              f"noise share {row['noise_share_pct']:>6.2f}%")

    pathlosses = pathloss_rows(distances)
    print(f"\npathloss exponent (full search over {FULLSEARCH_SAMPLES} samples)")
    for row in pathlosses:
        print(f"  {row['pathloss_exponent']:>4.1f}  median SIR {row['median_sir_db']:>6.1f} dB   "
              f"active {row['optimal_active']:.2f}   capacity {row['optimal_capacity']:.3f}")

    write_csv(args.output_dir / "sensitivity_area.csv", areas)
    write_csv(args.output_dir / "sensitivity_noise.csv", noises)
    write_csv(args.output_dir / "sensitivity_pathloss.csv", pathlosses)
    write_csv(args.output_dir / "sensitivity_min_distance.csv", [clamp])


if __name__ == "__main__":
    main()
