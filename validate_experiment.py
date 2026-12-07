"""Validate that data, labels, models, and results belong to one experiment."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from artifact_metadata import config_signature, require_compatible_metadata
from communication import compute_sample_capacities
from experiment_config import (
    AREA_SIZE,
    DATA_DIR,
    FIGURES_DIR,
    INPUT_DIM,
    K,
    MIN_DISTANCE,
    NOISE_POWER,
    NUM_ACTIONS,
    OUTPUT_DIM,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RESULTS_DIR,
    TEST_SAMPLE_COUNT,
    TRAIN_SAMPLE_COUNT,
)


DASHBOARD_DIR = Path("dashboard")


def load_table(path, expected_columns):
    table = np.loadtxt(path)
    table = np.atleast_2d(table)
    if table.shape[1] != expected_columns:
        raise ValueError(f"{path} has {table.shape[1]} columns; expected {expected_columns}.")
    if not np.all(np.isfinite(table)):
        raise ValueError(f"{path} contains non-finite values.")
    return table


def require_shape(name, value, expected_shape):
    if value.shape != expected_shape:
        raise ValueError(f"{name} has shape {value.shape}; expected {expected_shape}.")


def validate_channel_split(name, sample_count):
    H_rows = load_table(DATA_DIR / f"H_{name}.dat", INPUT_DIM)
    positions = load_table(DATA_DIR / f"positions_{name}.dat", 4 * K)
    require_shape(f"H_{name}", H_rows, (sample_count, INPUT_DIM))
    require_shape(f"positions_{name}", positions, (sample_count, 4 * K))

    routers = positions[:, : 2 * K].reshape(sample_count, K, 2)
    devices = positions[:, 2 * K :].reshape(sample_count, K, 2)
    if np.any(positions < 0.0) or np.any(positions > AREA_SIZE):
        raise ValueError(f"positions_{name} contains coordinates outside the simulation area.")

    displacement = devices[:, :, np.newaxis, :] - routers[:, np.newaxis, :, :]
    distances = np.maximum(np.linalg.norm(displacement, axis=-1), MIN_DISTANCE)
    expected_H = 1.0 / distances**PATHLOSS_EXPONENT
    actual_H = H_rows.reshape(sample_count, K, K)
    if not np.allclose(actual_H, expected_H, rtol=1e-12, atol=1e-15):
        error = np.max(np.abs(actual_H - expected_H))
        raise ValueError(f"H_{name} does not match its positions; max error is {error}.")
    return H_rows


def validate_label_split(name, H_rows, sample_count):
    labels = load_table(DATA_DIR / f"label_{name}.dat", K + 1)
    require_shape(f"label_{name}", labels, (sample_count, K + 1))
    powers = labels[:, 1:]
    if not np.all(np.isin(powers, POWER_CANDIDATES)):
        raise ValueError(f"label_{name} contains power values outside POWER_CANDIDATES.")

    calculated = compute_sample_capacities(H_rows, powers, K, NOISE_POWER)
    if not np.allclose(labels[:, 0], calculated, rtol=1e-9, atol=1e-10):
        error = np.max(np.abs(labels[:, 0] - calculated))
        raise ValueError(f"label_{name} capacities are inconsistent; max error is {error}.")
    return labels


def validate_labels():
    require_compatible_metadata(DATA_DIR / "channel_metadata.json", "channel_data")
    require_compatible_metadata(DATA_DIR / "label_metadata.json", "fullsearch_labels")
    H_train = validate_channel_split("train", TRAIN_SAMPLE_COUNT)
    H_test = validate_channel_split("test", TEST_SAMPLE_COUNT)
    labels_train = validate_label_split("train", H_train, TRAIN_SAMPLE_COUNT)
    labels_test = validate_label_split("test", H_test, TEST_SAMPLE_COUNT)

    avg_active = np.mean(np.sum(labels_test[:, 1:] > 0.0, axis=1))
    print(f"Labels OK: signature={config_signature()}")
    print(f"  train/test samples: {len(labels_train)}/{len(labels_test)}")
    print(f"  average test optimum: {labels_test[:, 0].mean():.6f}")
    print(f"  average active links: {avg_active:.4f}/{K}")
    return H_test, labels_test


RESULT_SPECS = {
    "Supervised DNN": {
        "file": "dnn_result.dat",
        "metadata": "dnn_metadata.json",
        "stage": "supervised_dnn",
        "columns": 4 + K,
        "capacity_column": 2,
        "ratio_column": 3,
        "power_slice": slice(4, 4 + K),
        "checkpoint": "trained_model.pt",
        "output_size": OUTPUT_DIM,
    },
    "Unsupervised DNN hard": {
        "file": "unsupervised_result.dat",
        "metadata": "unsupervised_metadata.json",
        "stage": "unsupervised_dnn",
        "columns": 6 + 2 * K,
        "capacity_column": 4,
        "ratio_column": 5,
        "power_slice": slice(6 + K, 6 + 2 * K),
        "checkpoint": "unsupervised_model.pt",
        "output_size": OUTPUT_DIM,
    },
    "DQN": {
        "file": "dqn_result.dat",
        "metadata": "dqn_metadata.json",
        "stage": "dqn",
        "columns": 5 + K,
        "capacity_column": 2,
        "ratio_column": 3,
        "power_slice": slice(5, 5 + K),
        "checkpoint": "dqn_model.pt",
        "output_size": NUM_ACTIONS,
    },
    # Both branching variants share one script and one architecture; only the
    # reward each Q-head regresses differs, so their tables have the same shape.
    "Branching DQN global": {
        "file": "branching_dqn_result.dat",
        "metadata": "branching_dqn_metadata.json",
        "stage": "branching_dqn",
        "columns": 4 + K,
        "capacity_column": 2,
        "ratio_column": 3,
        "power_slice": slice(4, 4 + K),
        "checkpoint": "branching_dqn_model.pt",
        "output_size": OUTPUT_DIM,
    },
    "Branching DQN difference": {
        "file": "branching_dqn_diff_result.dat",
        "metadata": "branching_dqn_diff_metadata.json",
        "stage": "branching_dqn_difference",
        "columns": 4 + K,
        "capacity_column": 2,
        "ratio_column": 3,
        "power_slice": slice(4, 4 + K),
        "checkpoint": "branching_dqn_diff_model.pt",
        "output_size": OUTPUT_DIM,
    },
}


def validate_checkpoint(path, expected_output_size):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to validate model checkpoints.") from exc

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("K") != K:
        raise ValueError(f"{path} has incompatible K.")
    if not np.array_equal(checkpoint.get("power_candidates"), POWER_CANDIDATES):
        raise ValueError(f"{path} has incompatible power candidates.")
    if checkpoint.get("noise_power") != NOISE_POWER:
        raise ValueError(f"{path} has incompatible noise power.")
    if checkpoint.get("config_signature") != config_signature():
        raise ValueError(f"{path} has incompatible configuration signature.")

    state = checkpoint["model_state_dict"]
    output_biases = [tensor for key, tensor in state.items() if key.endswith(".bias")]
    if not output_biases or output_biases[-1].numel() != expected_output_size:
        raise ValueError(f"{path} has an incompatible output layer.")


def validate_result(name, spec, H_test, labels_test):
    require_compatible_metadata(RESULTS_DIR / spec["metadata"], spec["stage"])
    result = load_table(RESULTS_DIR / spec["file"], spec["columns"])
    require_shape(spec["file"], result, (TEST_SAMPLE_COUNT, spec["columns"]))
    expected_indices = np.arange(1, TEST_SAMPLE_COUNT + 1)
    if not np.array_equal(result[:, 0], expected_indices):
        raise ValueError(f"{spec['file']} has invalid sample indices.")
    # Unsupervised evaluation stores label references as float32, so allow its
    # expected rounding error while still rejecting materially different runs.
    if not np.allclose(result[:, 1], labels_test[:, 0], rtol=1e-6, atol=1e-6):
        raise ValueError(f"{spec['file']} references another full-search experiment.")

    powers = result[:, spec["power_slice"]]
    if not np.all(np.isin(powers, POWER_CANDIDATES)):
        raise ValueError(f"{spec['file']} contains invalid hard powers.")
    calculated = compute_sample_capacities(H_test, powers, K, NOISE_POWER)
    stored_capacity = result[:, spec["capacity_column"]]
    if not np.allclose(stored_capacity, calculated, rtol=1e-6, atol=1e-7):
        raise ValueError(f"{spec['file']} contains inconsistent capacities.")
    stored_ratio = result[:, spec["ratio_column"]]
    if not np.allclose(stored_ratio, calculated / labels_test[:, 0], rtol=1e-6, atol=1e-7):
        raise ValueError(f"{spec['file']} contains inconsistent capacity ratios.")

    validate_checkpoint(RESULTS_DIR / spec["checkpoint"], spec["output_size"])
    print(
        f"{name} OK: average capacity={calculated.mean():.6f}, "
        f"average ratio={np.mean(calculated / labels_test[:, 0]):.6f}"
    )


def validate_summary(labels_test):
    require_compatible_metadata(RESULTS_DIR / "comparison_metadata.json", "method_comparison")
    with (RESULTS_DIR / "summary_table.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows or rows[0]["method"] != "Full-search":
        raise ValueError("summary_table.csv does not begin with Full-search.")
    stored_average = float(rows[0]["average_capacity"])
    if not np.isclose(stored_average, labels_test[:, 0].mean(), rtol=1e-9, atol=1e-10):
        raise ValueError("summary_table.csv references another full-search experiment.")


def validate_presentation_outputs(labels_test):
    require_compatible_metadata(RESULTS_DIR / "ber_metadata.json", "ber_simulation")
    require_compatible_metadata(RESULTS_DIR / "shannon_metadata.json", "shannon_throughput")
    require_compatible_metadata(FIGURES_DIR / "figure_metadata.json", "figures")
    require_compatible_metadata(DASHBOARD_DIR / "dashboard_metadata.json", "dashboard_data")

    figure_names = [
        "average_capacity_ratio.png",
        "capacity_ratio_boxplot.png",
        "dqn_action_distribution.png",
        "network_test_sample.png",
        "network_train_sample.png",
        "power_allocation_sample.png",
        "router_on_ratio.png",
        "test_channel_heatmap.png",
        "test_interference_graph.png",
    ]
    for name in figure_names:
        path = FIGURES_DIR / name
        if not path.exists() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty figure: {path}.")

    data_path = DASHBOARD_DIR / "data.js"
    text = data_path.read_text(encoding="utf-8")
    prefix = "window.EXPERIMENT_DATA = "
    if not text.startswith(prefix) or not text.rstrip().endswith(";"):
        raise ValueError("dashboard/data.js has an unexpected format.")
    dashboard_data = json.loads(text[len(prefix) :].strip()[:-1])
    if dashboard_data.get("configSignature") != config_signature():
        raise ValueError("Dashboard data has an incompatible configuration signature.")
    fullsearch = dashboard_data["methods"][0]
    if not np.isclose(fullsearch["capacity"], labels_test[:, 0].mean(), rtol=1e-9):
        raise ValueError("Dashboard data references another result set.")


def validate_results(H_test, labels_test):
    for name, spec in RESULT_SPECS.items():
        validate_result(name, spec, H_test, labels_test)
    validate_summary(labels_test)
    validate_presentation_outputs(labels_test)
    print("All result artifacts are compatible.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["labels", "results", "all"], default="all")
    args = parser.parse_args()

    H_test, labels_test = validate_labels()
    if args.stage in {"results", "all"}:
        validate_results(H_test, labels_test)


if __name__ == "__main__":
    main()
