"""Compare transmit-power cost and energy efficiency across every method."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "capstone-matplotlib-cache")
)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from artifact_metadata import require_compatible_metadata, write_metadata
from communication import compute_sample_capacities
from experiment_config import (
    DATA_DIR,
    FIGURES_DIR,
    K,
    NOISE_POWER,
    POWER_CANDIDATES,
    RANDOM_SEED,
    RESULTS_DIR,
)

ON_THRESHOLD = 1e-5
CAPACITY_TOLERANCE = 1e-6
REFERENCE_METHOD = "All-max"


def load_powers():
    """Return the chosen transmit-power vector of every method."""
    H_test = np.loadtxt(DATA_DIR / "H_test.dat")
    label_test = np.loadtxt(DATA_DIR / "label_test.dat")
    dnn_result = np.loadtxt(RESULTS_DIR / "dnn_result.dat")
    unsup_result = np.loadtxt(RESULTS_DIR / "unsupervised_result.dat")
    dqn_result = np.loadtxt(RESULTS_DIR / "dqn_result.dat")

    sample_count = min(
        H_test.shape[0],
        label_test.shape[0],
        dnn_result.shape[0],
        unsup_result.shape[0],
        dqn_result.shape[0],
    )
    if sample_count < H_test.shape[0]:
        print(f"Warning: using first {sample_count} samples because result lengths differ.")

    H_test = H_test[:sample_count]
    rng = np.random.default_rng(RANDOM_SEED)

    # Column offsets follow 06_compare_methods.py.
    powers = {
        "Full-search": label_test[:sample_count, 1 : 1 + K],
        "Supervised DNN": dnn_result[:sample_count, 4 : 4 + K],
        "Unsupervised DNN": unsup_result[:sample_count, 12 : 12 + K],
        "DQN": dqn_result[:sample_count, 5 : 5 + K],
        "Random": rng.choice(POWER_CANDIDATES, size=(sample_count, K)),
        REFERENCE_METHOD: np.full((sample_count, K), 1.0),
    }
    stored_capacities = {
        "Full-search": label_test[:sample_count, 0],
        "Supervised DNN": dnn_result[:sample_count, 2],
        "Unsupervised DNN": unsup_result[:sample_count, 4],
        "DQN": dqn_result[:sample_count, 2],
    }
    return H_test, powers, stored_capacities


def summarize(H_test, powers, stored_capacities):
    """Recompute capacity from the saved powers, then derive the power cost."""
    rows = []
    for method, power in powers.items():
        capacity = compute_sample_capacities(H_test, power, K, NOISE_POWER)

        stored = stored_capacities.get(method)
        if stored is not None and not np.allclose(capacity, stored, atol=CAPACITY_TOLERANCE):
            raise ValueError(
                f"{method}: capacity recomputed from the saved power vector does not "
                f"match the stored capacity column."
            )

        total_power = power.sum(axis=1)
        rows.append(
            {
                "method": method,
                "average_capacity": capacity.mean(),
                "average_total_power": total_power.mean(),
                "average_active_radios": (power >= ON_THRESHOLD).sum(axis=1).mean(),
                # Aggregate ratio, not the mean of per-sample ratios: a sample that
                # turns every router off has zero power and no finite per-sample value.
                "energy_efficiency": capacity.mean() / total_power.mean(),
            }
        )

    reference = next(row for row in rows if row["method"] == REFERENCE_METHOD)
    for row in rows:
        row["capacity_vs_allmax"] = row["average_capacity"] / reference["average_capacity"]
        row["power_vs_allmax"] = row["average_total_power"] / reference["average_total_power"]
    return rows


def print_table(rows):
    print()
    print(
        f"{'Method':<20} {'Capacity':>10} {'Power':>8} {'Radios ON':>10} "
        f"{'Efficiency':>11} {'vs All-max':>22}"
    )
    print("-" * 86)
    for row in rows:
        comparison = (
            f"{row['capacity_vs_allmax']:.2f}x cap, {row['power_vs_allmax']:.1%} pwr"
        )
        print(
            f"{row['method']:<20} "
            f"{row['average_capacity']:>10.4f} "
            f"{row['average_total_power']:>8.4f} "
            f"{row['average_active_radios']:>10.2f} "
            f"{row['energy_efficiency']:>11.4f} "
            f"{comparison:>22}"
        )


def save_csv(rows):
    path = RESULTS_DIR / "energy_summary.csv"
    columns = [
        "method",
        "average_capacity",
        "average_total_power",
        "average_active_radios",
        "energy_efficiency",
        "capacity_vs_allmax",
        "power_vs_allmax",
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            f.write(",".join(str(row[column]) for column in columns) + "\n")
    print(f"Saved {path}")


def save_figure(rows):
    names = [row["method"] for row in rows]
    capacity = [row["average_capacity"] for row in rows]
    power = [row["average_total_power"] for row in rows]
    radios = [row["average_active_radios"] for row in rows]

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    x = np.arange(len(names))
    width = 0.38
    axes[0].bar(x - width / 2, capacity, width, label="Sum capacity (bps/Hz)", color="#2563eb")
    axes[0].bar(x + width / 2, power, width, label="Total transmit power (normalized)", color="#f97316")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Average per test sample")
    axes[0].set_title("Capacity Achieved vs Transmit Power Spent")
    axes[0].legend(loc="best")

    axes[1].bar(x, radios, color="#0f766e")
    axes[1].axhline(K, color="gray", linestyle="--", linewidth=1.2, label=f"All {K} routers ON")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=20, ha="right")
    axes[1].set_ylim(0, K + 0.4)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].set_ylabel("Average number of active routers")
    axes[1].set_title("How Many Routers Stay ON")
    axes[1].legend(loc="best")

    path = FIGURES_DIR / "energy_efficiency.png"
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path}")


def print_headline(rows):
    reference = next(row for row in rows if row["method"] == REFERENCE_METHOD)
    best = max(
        (row for row in rows if row["method"] not in {"Full-search", REFERENCE_METHOD, "Random"}),
        key=lambda row: row["average_capacity"],
    )
    print()
    print("Presentation headline")
    print(
        f"  {best['method']} vs {REFERENCE_METHOD}: "
        f"{best['capacity_vs_allmax']:.2f}x capacity "
        f"using {best['power_vs_allmax']:.1%} of the transmit power "
        f"({1 - best['power_vs_allmax']:.1%} reduction)."
    )
    print(
        f"  Active routers: {reference['average_active_radios']:.2f} -> "
        f"{best['average_active_radios']:.2f} out of {K}."
    )


def main():
    require_compatible_metadata(DATA_DIR / "label_metadata.json", "fullsearch_labels")
    require_compatible_metadata(RESULTS_DIR / "dnn_metadata.json", "supervised_dnn")
    require_compatible_metadata(RESULTS_DIR / "unsupervised_metadata.json", "unsupervised_dnn")
    require_compatible_metadata(RESULTS_DIR / "dqn_metadata.json", "dqn")
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    H_test, powers, stored_capacities = load_powers()
    rows = summarize(H_test, powers, stored_capacities)

    print_table(rows)
    print_headline(rows)
    save_csv(rows)
    save_figure(rows)
    write_metadata(
        RESULTS_DIR / "energy_metadata.json",
        "energy_analysis",
        {
            "on_threshold": ON_THRESHOLD,
            "reference_method": REFERENCE_METHOD,
            "energy_efficiency_definition": "mean(sum capacity) / mean(total transmit power)",
        },
    )


if __name__ == "__main__":
    main()
