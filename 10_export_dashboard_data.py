"""Export validated experiment results for the static dashboard."""

import csv
import json
from pathlib import Path

import numpy as np

from artifact_metadata import config_signature, require_compatible_metadata, write_metadata
from experiment_config import DATA_DIR, K, RESULTS_DIR


DASHBOARD_DIR = Path("dashboard")
SAMPLE_NUMBER = 559

# K generalisation results produced on the GPU server by 19_extrapolation.py.
# The dashboard shows them when present and hides the panel when they are not.
EXTRAPOLATION_CSV = Path("results_mixed_server/extrapolation.csv")

# Three-seed repetitions.  Error bars need the centre and the whisker to come
# from the same study, so panels that show a whisker also show the seed mean
# rather than the single run stored in summary_table.csv.
SEED_DECODING_CSV = "topn_decoding_3seed.csv"   # 13_topn_decoding.py, K = 6
GNN_SEED_CSV = "gnn_variable_k_3seed.csv"       # 22_gnn_seed_summary.py, K = 4..10

# (method, episodes) in the seed study -> the display name used everywhere else.
# The 50k rows are the configurations that summary_table.csv also reports.
SEED_METHOD_NAMES = {
    ("supervised_dnn", "-"): "Supervised DNN",
    ("unsupervised_dnn", "-"): "Unsupervised DNN hard",
    ("joint_dqn", "50k"): "DQN",
    ("branching_global", "50k"): "Branching DQN global",
    ("branching_diff", "50k"): "Branching DQN difference",
}

COLORS = {
    "Full-search": "#2563eb",
    "Supervised DNN": "#07966f",
    "Unsupervised DNN hard": "#b7791f",
    "DQN": "#d6455d",
    "Branching DQN global": "#7c5cbf",
    "Branching DQN difference": "#9a6fd4",
    "Greedy": "#8a6d3b",
    "Best-of-100": "#a08a5c",
    "Random": "#64748b",
    "All-max": "#94a3b8",
}

# Panels fed by 07_ber_simulation.py / 08_shannon_throughput.py, which were
# written before the branching DQN existed and therefore cover fewer methods.
LINK_LEVEL_METHODS = [
    "Full-search",
    "Supervised DNN",
    "Unsupervised DNN hard",
    "DQN",
    "Random",
    "All-max",
]

# Every method in the capacity comparison, branching DQN included.
# The two classical heuristics (heuristics.py) sit between the learned methods
# and the bounds, so the chart shows where an untrained method lands.
CAPACITY_METHODS = LINK_LEVEL_METHODS[:4] + [
    "Branching DQN global",
    "Branching DQN difference",
    "Greedy",
    "Best-of-100",
] + LINK_LEVEL_METHODS[4:]


def comparison_top_n():
    """The decoding budget that produced the stored top-N numbers.

    Read from the comparison metadata rather than re-imported from
    decoding.py, so the dashboard always labels the figures with the N that
    actually generated them (and so this exporter stays torch-free).
    """
    metadata = json.loads(
        (RESULTS_DIR / "comparison_metadata.json").read_text(encoding="utf-8")
    )
    return int(metadata["details"]["top_n"])


def read_csv_by_method(path):
    with path.open(encoding="utf-8", newline="") as file:
        return {row["method"]: row for row in csv.DictReader(file)}


def optional_float(rows, name, column):
    """Return a column value, or None when that method was never simulated."""
    row = rows.get(name)
    if row is None or not row[column]:
        return None
    return float(row[column])


def method_summary(name, capacity_rows, ber_rows, shannon_rows):
    capacity = capacity_rows[name]
    return {
        "name": name.replace(" hard", ""),
        "ratio": float(capacity["average_ratio"]),
        "capacity": float(capacity["average_capacity"]),
        "active": optional_float(ber_rows, name, "avg_active_links"),
        "ber": optional_float(ber_rows, name, "avg_active_ber"),
        "reliableBits": optional_float(shannon_rows, name, "avg_reliable_bits_per_sample"),
        "color": COLORS[name],
    }


def read_seed_decoding(path, top_n):
    """Three-seed mean and standard deviation per method, keyed by display name."""
    if not path.exists():
        return {}
    table = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            name = SEED_METHOD_NAMES.get((row["method"], row["episodes"]))
            if name is None:
                continue
            table[name] = {
                "argmax": float(row["top1_mean"]),      # budget 1 is the argmax
                "argmaxStd": float(row["top1_std"]),
                "topn": float(row[f"top{top_n}_mean"]),
                "topnStd": float(row[f"top{top_n}_std"]),
                "seeds": int(row["seeds"]),
            }
    return table


def decoding_summary(capacity_rows, seed_table):
    """Argmax vs top-N decoding for every learned method.

    Taking the argmax per router ignores that the routers interfere with each
    other; re-scoring the N best joint candidates recovers most of the gap to
    full search.  This is the project's central result, so the dashboard shows
    it rather than the argmax numbers alone.

    Where a three-seed repetition exists the panel plots its mean with a
    +/- one standard deviation whisker, and keeps the single run alongside so
    the difference between the two stays visible instead of being quietly
    replaced.
    """
    rows = []
    for name in CAPACITY_METHODS:
        row = capacity_rows[name]
        if not row["topn_average_ratio"]:
            continue  # baselines and full search are not decoded
        single_argmax = float(row["average_ratio"])
        single_topn = float(row["topn_average_ratio"])
        seed = seed_table.get(name)
        argmax = seed["argmax"] if seed else single_argmax
        topn = seed["topn"] if seed else single_topn
        rows.append({
            "name": name.replace(" hard", ""),
            "argmax": argmax,
            "topn": topn,
            "argmaxStd": seed["argmaxStd"] if seed else None,
            "topnStd": seed["topnStd"] if seed else None,
            "seeds": seed["seeds"] if seed else 1,
            "singleArgmax": single_argmax,
            "singleTopn": single_topn,
            "gain": (topn - argmax) * 100.0,  # percentage points
            "color": COLORS[name],
        })
    return rows


def gnn_seed_summary(path):
    """GNN accuracy per router count, averaged over the training seeds.

    The point of this panel is the spread, not the mean: argmax moves with the
    seed because it hinges on which candidate wins by a hair, while top-N
    re-scoring lands on the same answer whatever the seed.
    """
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            rows.append({
                "k": int(row["k"]),
                "seeds": int(row["seeds"]),
                "argmax": float(row["argmax_ratio_mean"]),
                "argmaxStd": float(row["argmax_ratio_std"]),
                "topn": float(row["topn_ratio_mean"]),
                "topnStd": float(row["topn_ratio_std"]),
            })
    return rows


def scaling_summary(path):
    """GNN accuracy and runtime at router counts it was never trained on.

    Ordered so the realistic deployments come first. A device sits near its own
    router in a real IoT network; the unconstrained condition scatters routers
    and devices independently over the whole area, which puts a neighbour's
    router closer than your own and drives median link SIR negative. That is a
    worst case to bound the method, not the setting it is meant for, so it is
    reported last and labelled as such.
    """
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            radius = row["pairing_radius"]
            realistic = bool(radius)
            rows.append({
                "k": int(row["k"]),
                "condition": f"반경 {float(radius):.0f}m" if realistic else "제약 없음",
                "realistic": realistic,
                # Sort key: tighter pairing first, unconstrained last.
                "radius": float(radius) if realistic else float("inf"),
                "sirDb": float(row["median_link_sir_db"]),
                "argmax": float(row["argmax_ratio"]),
                "topn": float(row["topn_ratio"]),
                "localSearch": float(row["local_search_ratio"]),
                "modelMs": float(row["model_ms"]),
                "localSearchMs": float(row["local_search_ms"]),
                "fullSearchSeconds": float(row["full_search_seconds"]),
            })
    rows.sort(key=lambda row: (row["radius"], row["k"]))
    for row in rows:
        row.pop("radius")
    return rows


def main():
    require_compatible_metadata(RESULTS_DIR / "comparison_metadata.json", "method_comparison")
    require_compatible_metadata(RESULTS_DIR / "ber_metadata.json", "ber_simulation")
    require_compatible_metadata(RESULTS_DIR / "shannon_metadata.json", "shannon_throughput")

    top_n = comparison_top_n()
    capacity_rows = read_csv_by_method(RESULTS_DIR / "summary_table.csv")
    seed_table = read_seed_decoding(RESULTS_DIR / SEED_DECODING_CSV, top_n)
    ber_rows = read_csv_by_method(RESULTS_DIR / "ber_summary.csv")
    shannon_rows = read_csv_by_method(RESULTS_DIR / "shannon_summary.csv")
    methods = [
        method_summary(name, capacity_rows, ber_rows, shannon_rows)
        for name in CAPACITY_METHODS
    ]

    ratio_table = np.loadtxt(RESULTS_DIR / "method_capacity_ratios.dat")
    ratio_preview = [
        {
            "sample": int(row[0]),
            "full": float(row[1]),
            "supervised": float(row[2]),
            "unsupervised": float(row[4]),
            "dqn": float(row[5]),
        }
        for row in ratio_table[:8]
    ]

    row_index = SAMPLE_NUMBER - 1
    label_test = np.loadtxt(DATA_DIR / "label_test.dat")
    dnn_result = np.loadtxt(RESULTS_DIR / "dnn_result.dat")
    unsup_result = np.loadtxt(RESULTS_DIR / "unsupervised_result.dat")
    dqn_result = np.loadtxt(RESULTS_DIR / "dqn_result.dat")
    sample_powers = [
        {
            "name": "Full-search",
            "ratio": 1.0,
            "color": COLORS["Full-search"],
            "powers": label_test[row_index, 1 : 1 + K].tolist(),
        },
        {
            "name": "Supervised DNN",
            "ratio": float(dnn_result[row_index, 3]),
            "color": COLORS["Supervised DNN"],
            "powers": dnn_result[row_index, 4 : 4 + K].tolist(),
        },
        {
            "name": "Unsupervised DNN",
            "ratio": float(unsup_result[row_index, 5]),
            "color": COLORS["Unsupervised DNN hard"],
            "powers": unsup_result[row_index, 12 : 12 + K].tolist(),
        },
        {
            "name": "DQN",
            "ratio": float(dqn_result[row_index, 3]),
            "color": COLORS["DQN"],
            "powers": dqn_result[row_index, 5 : 5 + K].tolist(),
        },
    ]

    dashboard_data = {
        "configSignature": config_signature(),
        "sampleNumber": SAMPLE_NUMBER,
        "topN": top_n,
        "methods": methods,
        "linkLevelMethods": [name.replace(" hard", "") for name in LINK_LEVEL_METHODS],
        "decoding": decoding_summary(capacity_rows, seed_table),
        "gnnSeeds": gnn_seed_summary(RESULTS_DIR / GNN_SEED_CSV),
        "scaling": scaling_summary(EXTRAPOLATION_CSV),
        "ratioPreview": ratio_preview,
        "samplePowers": sample_powers,
    }
    DASHBOARD_DIR.mkdir(exist_ok=True)
    output = "window.EXPERIMENT_DATA = " + json.dumps(dashboard_data, indent=2) + ";\n"
    (DASHBOARD_DIR / "data.js").write_text(output, encoding="utf-8")
    write_metadata(
        DASHBOARD_DIR / "dashboard_metadata.json",
        "dashboard_data",
        {"sample_number": SAMPLE_NUMBER, "top_n": top_n},
    )
    print(f"Saved {DASHBOARD_DIR / 'data.js'}")
    print(f"  methods {len(methods)}, decoding {len(dashboard_data['decoding'])}, "
          f"scaling {len(dashboard_data['scaling'])}, "
          f"gnn seeds {len(dashboard_data['gnnSeeds'])}")


if __name__ == "__main__":
    main()
