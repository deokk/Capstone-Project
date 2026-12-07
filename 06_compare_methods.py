"""Compare every power-control method under both decoding rules.

Each learned method is reported twice. The argmax column is what the training
script saved: every router takes its own highest-scoring power. The top-N column
keeps those same trained scores but lets the routers be chosen together, by
checking the real sum capacity of the N best-scoring complete vectors (see
`decoding.py`). Only the channel matrix H is used, so both columns describe
something that can run at deployment time.

The joint DQN scores complete vectors already, so it gains little from top-N and
acts as the control: a large gain for the factorized methods and a small one for
the joint model means the loss came from decoding, not from model capacity.
"""

import numpy as np

from artifact_metadata import require_compatible_metadata, write_metadata
from communication import compute_sample_capacities, compute_sum_capacity
from decoding import DEFAULT_TOP_N, decode_checkpoint
from heuristics import best_of_n_random, evaluate_many, greedy_activation
from experiment_config import DATA_DIR, INPUT_DIM, K, NOISE_POWER, POWER_CANDIDATES, RANDOM_SEED, RESULTS_DIR

ON_THRESHOLD = 1e-5

# name, result file, expected columns, capacity column, power columns, checkpoint, joint head
# Candidates best-of-N random tries per sample; matches 26_placement_robustness.py.
BEST_OF_N_TRIES = 100

LEARNED_METHODS = (
    ("Supervised DNN", "dnn_result.dat", 10, 2, (4, 10), "trained_model.pt", False),
    ("Unsupervised DNN hard", "unsupervised_result.dat", 18, 4, (12, 18), "unsupervised_model.pt", False),
    ("DQN", "dqn_result.dat", 11, 2, (5, 11), "dqn_model.pt", True),
    ("Branching DQN global", "branching_dqn_result.dat", 10, 2, (4, 10), "branching_dqn_model.pt", False),
    ("Branching DQN difference", "branching_dqn_diff_result.dat", 10, 2, (4, 10), "branching_dqn_diff_model.pt", False),
)

REQUIRED_METADATA = (
    ("dnn_metadata.json", "supervised_dnn"),
    ("unsupervised_metadata.json", "unsupervised_dnn"),
    ("dqn_metadata.json", "dqn"),
    ("branching_dqn_metadata.json", "branching_dqn"),
    ("branching_dqn_diff_metadata.json", "branching_dqn_difference"),
)

SUMMARY_COLUMNS = (
    "method",
    "average_capacity",
    "average_ratio",
    "median_ratio",
    "minimum_ratio",
    "maximum_ratio",
    "std_ratio",
    "topn_average_capacity",
    "topn_average_ratio",
)


def load_results():
    """Load the channel data and every saved per-sample result table."""
    H_test = np.loadtxt(DATA_DIR / "H_test.dat")
    label_test = np.loadtxt(DATA_DIR / "label_test.dat")

    if H_test.shape[1] != INPUT_DIM:
        raise ValueError(f"H_test must have {INPUT_DIM} columns.")
    if label_test.shape[1] != K + 1:
        raise ValueError(f"label_test must have {K + 1} columns.")

    results = {}
    for name, filename, expected_columns, _, _, _, _ in LEARNED_METHODS:
        table = np.loadtxt(RESULTS_DIR / filename)
        if table.shape[1] != expected_columns:
            raise ValueError(f"{filename} must have {expected_columns} columns.")
        results[name] = table

    sample_count = min(
        [H_test.shape[0], label_test.shape[0]] + [table.shape[0] for table in results.values()]
    )
    if sample_count < H_test.shape[0]:
        print(f"Warning: using first {sample_count} samples because result lengths differ.")

    trimmed = {name: table[:sample_count] for name, table in results.items()}
    return H_test[:sample_count], label_test[:sample_count], trimmed


def decode_topn_capacities(H_test, results, top_n):
    """Re-decode every learned method with top-N selection.

    Decoding with `top_n = 1` must reproduce the power vectors the training
    script already saved. Checking that first means a mismatch in the checkpoint
    or in the joint DQN's action order is caught here instead of quietly
    changing the reported numbers.
    """
    H = H_test.reshape(-1, K, K)
    capacities = {}

    for name, _, _, _, (start, stop), checkpoint, joint_head in LEARNED_METHODS:
        stored_power = results[name][:, start:stop]

        argmax_power = decode_checkpoint(RESULTS_DIR / checkpoint, H, joint_head, 1)
        if not np.allclose(stored_power, argmax_power):
            raise ValueError(
                f"{name}: decoding {checkpoint} with top_n=1 does not reproduce the power "
                f"vectors stored in its result file."
            )

        topn_power = decode_checkpoint(RESULTS_DIR / checkpoint, H, joint_head, top_n)
        capacities[name] = compute_sample_capacities(H_test, topn_power, K, NOISE_POWER)

    return capacities


def compute_baseline_capacities(H_test):
    """Capacities of the non-learned references.

    Random and all-max bound the problem from below; sequential greedy and
    best-of-N random are the ordinary engineering heuristics (heuristics.py),
    which say where a method with no training at all lands.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    random_capacity = np.zeros(H_test.shape[0])
    allmax_capacity = np.zeros(H_test.shape[0])
    allmax_power = np.full(K, 1.0)

    for i in range(H_test.shape[0]):
        H = H_test[i].reshape(K, K)
        random_power = rng.choice(POWER_CANDIDATES, size=K)
        random_capacity[i] = compute_sum_capacity(H, random_power, NOISE_POWER)
        allmax_capacity[i] = compute_sum_capacity(H, allmax_power, NOISE_POWER)

    H_batch = H_test.reshape(-1, K, K)
    _, greedy_capacity = evaluate_many(H_batch, greedy_activation)
    _, bestofn_capacity = evaluate_many(
        H_batch, best_of_n_random, tries=BEST_OF_N_TRIES, rng=np.random.default_rng(RANDOM_SEED)
    )
    return {
        "Random": random_capacity,
        "All-max": allmax_capacity,
        "Greedy": greedy_capacity,
        f"Best-of-{BEST_OF_N_TRIES}": bestofn_capacity,
    }


def summarize_method(method_name, capacity, fullsearch_capacity, topn_capacity=None):
    ratio = capacity / fullsearch_capacity
    row = {
        "method": method_name,
        "average_capacity": np.mean(capacity),
        "average_ratio": np.mean(ratio),
        "median_ratio": np.median(ratio),
        "minimum_ratio": np.min(ratio),
        "maximum_ratio": np.max(ratio),
        "std_ratio": np.std(ratio),
        "topn_average_capacity": "",
        "topn_average_ratio": "",
    }
    if topn_capacity is not None:
        row["topn_average_capacity"] = np.mean(topn_capacity)
        row["topn_average_ratio"] = np.mean(topn_capacity / fullsearch_capacity)
    return row


def format_ratio(value):
    return f"{value:>12.6e}" if value != "" else f"{'-':>12}"


def print_summary_table(rows, top_n):
    print()
    print(
        f"{'Method':<26} {'Avg Capacity':>14} {'Avg Ratio':>12} "
        f"{'Median':>12} {'Min':>12} {'Max':>12} {'Std':>12} {f'Top-{top_n} Ratio':>12}"
    )
    print("-" * 118)

    for row in rows:
        print(
            f"{row['method']:<26} "
            f"{row['average_capacity']:>14.6e} "
            f"{row['average_ratio']:>12.6e} "
            f"{row['median_ratio']:>12.6e} "
            f"{row['minimum_ratio']:>12.6e} "
            f"{row['maximum_ratio']:>12.6e} "
            f"{row['std_ratio']:>12.6e} "
            f"{format_ratio(row['topn_average_ratio'])}"
        )


def print_decoding_gain(rows, top_n):
    """The control-group read: how much each method gains from joint selection."""
    print()
    print(f"Gain from top-{top_n} decoding (same trained scores, joint selection)")
    for row in rows:
        if row["topn_average_ratio"] == "":
            continue
        gain = (row["topn_average_ratio"] - row["average_ratio"]) * 100
        print(f"  {row['method']:<26} {row['average_ratio']:.2%} -> {row['topn_average_ratio']:.2%}  ({gain:+.2f}pp)")


def save_summary_table(rows):
    path = RESULTS_DIR / "summary_table.csv"
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(SUMMARY_COLUMNS) + "\n")
        for row in rows:
            f.write(",".join(str(row[column]) for column in SUMMARY_COLUMNS) + "\n")
    print(f"Saved {path}")


def save_capacity_ratios(fullsearch_capacity, argmax_capacities, topn_capacities, unsup_soft, random_capacity, allmax_capacity):
    """Per-sample ratios.

    Columns 0-7 keep their original meaning because 09 and 10 read them by
    position; everything new is appended after them.
    """
    sample_count = fullsearch_capacity.shape[0]
    columns = [
        np.arange(1, sample_count + 1),
        np.ones(sample_count),
        argmax_capacities["Supervised DNN"] / fullsearch_capacity,
        unsup_soft / fullsearch_capacity,
        argmax_capacities["Unsupervised DNN hard"] / fullsearch_capacity,
        argmax_capacities["DQN"] / fullsearch_capacity,
        random_capacity / fullsearch_capacity,
        allmax_capacity / fullsearch_capacity,
        argmax_capacities["Branching DQN global"] / fullsearch_capacity,
        argmax_capacities["Branching DQN difference"] / fullsearch_capacity,
    ]
    columns += [
        topn_capacities[name] / fullsearch_capacity
        for name, *_ in LEARNED_METHODS
    ]

    path = RESULTS_DIR / "method_capacity_ratios.dat"
    np.savetxt(path, np.column_stack(columns))
    print(f"Saved {path}")


def print_power_analysis(name, powers):
    average_power = np.mean(powers, axis=0)
    on_fraction = np.mean(powers > ON_THRESHOLD, axis=0)

    print()
    print(f"{name} power analysis")
    print(f"Average selected power per router: {format_vector(average_power)}")
    print(f"ON fraction per router:          {format_vector(on_fraction)}")


def print_dqn_action_analysis(dqn_result):
    action_indices = dqn_result[:, 4].astype(int)
    unique_actions, counts = np.unique(action_indices, return_counts=True)
    order = np.argsort(counts)[::-1]

    print()
    print("DQN action analysis")
    print(f"Unique actions selected: {len(unique_actions)}")
    print("Top 10 action indices and counts:")
    for index in order[:10]:
        print(f"  action {unique_actions[index]:4d}: {counts[index]}")

    print_power_analysis("DQN", dqn_result[:, 5:11])


def format_vector(values):
    return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"


def main():
    require_compatible_metadata(DATA_DIR / "label_metadata.json", "fullsearch_labels")
    for filename, stage in REQUIRED_METADATA:
        require_compatible_metadata(RESULTS_DIR / filename, stage)
    RESULTS_DIR.mkdir(exist_ok=True)

    H_test, label_test, results = load_results()
    fullsearch_capacity = label_test[:, 0]

    argmax_capacities = {
        name: results[name][:, capacity_column]
        for name, _, _, capacity_column, _, _, _ in LEARNED_METHODS
    }
    unsup_soft_capacity = results["Unsupervised DNN hard"][:, 2]
    baselines = compute_baseline_capacities(H_test)
    random_capacity, allmax_capacity = baselines["Random"], baselines["All-max"]

    print(f"Re-decoding every method with top-{DEFAULT_TOP_N} selection ...")
    topn_capacities = decode_topn_capacities(H_test, results, DEFAULT_TOP_N)

    rows = [summarize_method("Full-search", fullsearch_capacity, fullsearch_capacity)]
    rows.append(
        summarize_method("Unsupervised DNN soft", unsup_soft_capacity, fullsearch_capacity)
    )
    for name, *_ in LEARNED_METHODS:
        rows.append(
            summarize_method(name, argmax_capacities[name], fullsearch_capacity, topn_capacities[name])
        )
    # Heuristics first, then the two bounds, so the table reads best to worst.
    for name in ("Greedy", f"Best-of-{BEST_OF_N_TRIES}", "Random", "All-max"):
        rows.append(summarize_method(name, baselines[name], fullsearch_capacity))

    print_summary_table(rows, DEFAULT_TOP_N)
    print_decoding_gain(rows, DEFAULT_TOP_N)
    save_summary_table(rows)
    save_capacity_ratios(
        fullsearch_capacity,
        argmax_capacities,
        topn_capacities,
        unsup_soft_capacity,
        random_capacity,
        allmax_capacity,
    )

    print_dqn_action_analysis(results["DQN"])
    print_power_analysis("Supervised DNN", results["Supervised DNN"][:, 4:10])
    print_power_analysis("Unsupervised DNN hard", results["Unsupervised DNN hard"][:, 12:18])
    write_metadata(
        RESULTS_DIR / "comparison_metadata.json",
        "method_comparison",
        {"top_n": DEFAULT_TOP_N, "methods": [name for name, *_ in LEARNED_METHODS]},
    )


if __name__ == "__main__":
    main()
