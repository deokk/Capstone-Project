"""Measure how full search and DNN inference scale with the number of routers.

Full search evaluates every power vector, so its cost grows as
len(POWER_CANDIDATES) ** K. A DNN answers with one forward pass whose size grows
only polynomially in K. This script measures both on the same CPU so the
presentation can quote real numbers instead of an asymptotic argument.
"""

import argparse
import importlib.util
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "capstone-matplotlib-cache")
)

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch import nn

from artifact_metadata import write_metadata
from experiment_config import (
    AREA_SIZE,
    EPSILON,
    FIGURES_DIR,
    MIN_DISTANCE,
    NOISE_POWER,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RANDOM_SEED,
    RESULTS_DIR,
)

HIDDEN_SIZE = 200
DEFAULT_K_VALUES = [6, 8, 10]
ACTION_CHUNK = 200_000
TIME_BUDGET_SECONDS = 2.0
MAX_REPEATS = 50
# Several candidate real-time budgets for one power-control decision.
# No single budget is defensible on its own (see PROJECT_PROGRESS.md 3.1), so the
# figure shows a 1000x range instead: full search crosses all of them within a few
# routers, which is the actual point.
REALTIME_BUDGETS_MS = (1.0, 10.0, 100.0, 1000.0)


def load_channel_model():
    """Import compute_channel_gain from 01_generate_H.py.

    The filename starts with a digit, so it cannot be imported normally. Loading
    it by path keeps the channel model defined in exactly one place.
    """
    path = Path(__file__).parent / "01_generate_H.py"
    spec = importlib.util.spec_from_file_location("generate_H", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_channel_gain


def random_channel(rng, k, compute_channel_gain):
    """Build one K x K channel matrix from random positions."""
    routers = rng.uniform(0.0, AREA_SIZE, size=(1, k, 2))
    devices = rng.uniform(0.0, AREA_SIZE, size=(1, k, 2))
    H = compute_channel_gain(routers, devices, PATHLOSS_EXPONENT, MIN_DISTANCE)
    return H[0]


def action_chunk(start, stop, k):
    """Return power vectors for action indices [start, stop) without storing all of them."""
    num_candidates = len(POWER_CANDIDATES)
    remaining = np.arange(start, stop, dtype=np.int64)
    powers = np.empty((stop - start, k))
    for router in range(k):
        powers[:, router] = POWER_CANDIDATES[remaining % num_candidates]
        remaining //= num_candidates
    return powers


def full_search(H, k):
    """Exhaustively evaluate every power vector in memory-bounded chunks."""
    num_actions = len(POWER_CANDIDATES) ** k
    direct_gain = np.diag(H)
    best_capacity = -np.inf

    for start in range(0, num_actions, ACTION_CHUNK):
        stop = min(start + ACTION_CHUNK, num_actions)
        powers = action_chunk(start, stop, k)
        desired = powers * direct_gain
        interference = powers.dot(H.T) - desired
        sinr = desired / (NOISE_POWER + interference)
        capacity = np.log2(1.0 + np.maximum(sinr, 0.0)).sum(axis=1)
        best_capacity = max(best_capacity, capacity.max())

    return best_capacity


def build_dnn(k):
    """Build the same architecture used by 03/04 for an arbitrary K.

    Only the shape matters here: forward-pass time does not depend on whether
    the weights are trained.
    """
    model = nn.Sequential(
        nn.Linear(k * k, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
        nn.ReLU(),
        nn.Linear(HIDDEN_SIZE, k * len(POWER_CANDIDATES)),
    )
    model.eval()
    return model


def dnn_predict(model, x, k):
    with torch.no_grad():
        logits = model(x).view(-1, k, len(POWER_CANDIDATES))
        return POWER_CANDIDATES[logits.argmax(dim=2).numpy()]


def measure(run):
    """Time one call, then repeat within a fixed budget. Returns milliseconds."""
    run()  # warm up caches and lazy allocations
    start = time.perf_counter()
    run()
    first = time.perf_counter() - start

    repeats = max(1, min(MAX_REPEATS, int(TIME_BUDGET_SECONDS / max(first, 1e-9))))
    start = time.perf_counter()
    for _ in range(repeats):
        run()
    elapsed = time.perf_counter() - start
    return elapsed / repeats * 1000.0, repeats


def dqn_output_parameters(k):
    """Parameter count of a DQN whose output layer is one neuron per action."""
    return HIDDEN_SIZE * (len(POWER_CANDIDATES) ** k)


def benchmark(k_values):
    compute_channel_gain = load_channel_model()
    rng = np.random.default_rng(RANDOM_SEED)
    torch.set_num_threads(1)  # single CPU core: the worst case a deployed AP would face

    rows = []
    for k in k_values:
        num_actions = len(POWER_CANDIDATES) ** k
        H = random_channel(rng, k, compute_channel_gain)

        model = build_dnn(k)
        x = torch.from_numpy(
            np.log10(H.reshape(1, -1) + EPSILON).astype(np.float32)
        )

        print(f"K = {k:2d}  ({num_actions:,} power vectors) ...", flush=True)
        fullsearch_ms, fullsearch_repeats = measure(lambda: full_search(H, k))
        dnn_ms, dnn_repeats = measure(lambda: dnn_predict(model, x, k))

        rows.append(
            {
                "k": k,
                "num_actions": num_actions,
                "fullsearch_ms": fullsearch_ms,
                "fullsearch_repeats": fullsearch_repeats,
                "dnn_ms": dnn_ms,
                "dnn_repeats": dnn_repeats,
                "speedup": fullsearch_ms / dnn_ms,
                "dqn_output_parameters": dqn_output_parameters(k),
            }
        )
    return rows


def print_table(rows):
    print()
    print(
        f"{'K':>3} {'Power vectors':>16} {'Full search':>14} {'DNN':>10} "
        f"{'Speedup':>10} {'Real time?':>11}"
    )
    print("-" * 70)
    for row in rows:
        feasible = "yes" if row["fullsearch_ms"] <= max(REALTIME_BUDGETS_MS) else "NO"
        print(
            f"{row['k']:>3} "
            f"{row['num_actions']:>16,} "
            f"{row['fullsearch_ms']:>11.2f} ms "
            f"{row['dnn_ms']:>7.3f} ms "
            f"{row['speedup']:>9.0f}x "
            f"{feasible:>11}"
        )
    print()
    print("Smallest K whose full search exceeds each candidate budget:")
    for budget in REALTIME_BUDGETS_MS:
        over = [row["k"] for row in rows if row["fullsearch_ms"] > budget]
        reached = f"K = {min(over)}" if over else f"beyond K = {max(r['k'] for r in rows)}"
        print(f"  {budget:>7.0f} ms  ->  {reached}")
    print()
    print("DQN output layer (one neuron per action) does not scale:")
    for row in rows:
        parameters = row["dqn_output_parameters"]
        print(f"  K = {row['k']:2d}: {parameters:>18,} weights  ({parameters * 4 / 1e9:.2f} GB in float32)")


def save_csv(rows):
    path = RESULTS_DIR / "scalability_benchmark.csv"
    columns = [
        "k",
        "num_actions",
        "fullsearch_ms",
        "fullsearch_repeats",
        "dnn_ms",
        "dnn_repeats",
        "speedup",
        "dqn_output_parameters",
    ]
    with path.open("w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            f.write(",".join(str(row[column]) for column in columns) + "\n")
    print(f"Saved {path}")


def save_figure(rows):
    k_values = [row["k"] for row in rows]
    fullsearch = [row["fullsearch_ms"] for row in rows]
    dnn = [row["dnn_ms"] for row in rows]

    plt.figure(figsize=(9, 5.5))
    plt.semilogy(k_values, fullsearch, "o-", color="#dc2626", linewidth=2, label="Full search")
    plt.semilogy(k_values, dnn, "s-", color="#2563eb", linewidth=2, label="DNN inference")
    for index, budget in enumerate(REALTIME_BUDGETS_MS):
        plt.axhline(
            budget,
            color="gray",
            linestyle="--",
            linewidth=1.1,
            zorder=1,
            label="Candidate real-time budgets" if index == 0 else None,
        )
        plt.annotate(
            f"{budget:.0f} ms" if budget < 1000 else "1 s",
            (max(k_values) + 0.18, budget),
            textcoords="offset points",
            xytext=(0, 5),
            fontsize=9,
            color="gray",
            va="bottom",
            ha="left",
            annotation_clip=False,
        )
    for row in rows:
        plt.annotate(
            f"{row['fullsearch_ms']:.1f} ms",
            (row["k"], row["fullsearch_ms"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
        )

    plt.xticks(k_values)
    span = max(k_values) - min(k_values)
    plt.xlim(min(k_values) - span * 0.08, max(k_values) + span * 0.22)  # room for budget labels
    plt.ylim(min(dnn) / 3.0, max(fullsearch) * 6.0)  # headroom for the point annotations
    plt.grid(alpha=0.3, which="both")
    plt.xlabel("Number of routers K")
    plt.ylabel("Time per decision (ms, log scale)")
    plt.title("Full Search Explodes with K, DNN Inference Does Not", pad=30)
    plt.text(
        0.5, 1.015,
        "Any budget from 1 ms to 1 s is crossed between K = 6 and K = 10",
        transform=plt.gca().transAxes, ha="center", va="bottom", fontsize=10.5, color="#555555",
    )
    plt.legend(loc="best")

    path = FIGURES_DIR / "scalability_benchmark.png"
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark full search against DNN inference.")
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=DEFAULT_K_VALUES,
        help="Router counts to measure. K = 12 needs several minutes per sample.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if any(k < 1 for k in args.k_values):
        raise ValueError("k-values must be positive.")

    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    rows = benchmark(sorted(args.k_values))
    print_table(rows)
    save_csv(rows)
    save_figure(rows)
    write_metadata(
        RESULTS_DIR / "scalability_metadata.json",
        "scalability_benchmark",
        {
            "k_values": args.k_values,
            "hidden_size": HIDDEN_SIZE,
            "torch_threads": 1,
            "realtime_budgets_ms": list(REALTIME_BUDGETS_MS),
            "note": (
                "Timing only. Channels are freshly generated and the DNN weights are "
                "untrained, because forward-pass time does not depend on the weights."
            ),
        },
    )


if __name__ == "__main__":
    main()
