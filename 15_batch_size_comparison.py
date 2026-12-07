"""Compare supervised DNN training batch sizes under both decoding rules.

Every method except the supervised DNN already trains with batch size 128, and
the H100 repeat runs used 128 for all of them. The supervised script still
defaults to 32, so the final report has to pick one convention. This script
supplies the evidence: it trains the same network at each batch size over
several seeds and reports what actually changes.

Both decodings are reported, because they can disagree. A batch size that looks
better under independent argmax may be indistinguishable once the routers are
allowed to be chosen together, and the top-N column is the one the rest of the
pipeline now uses.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from artifact_metadata import write_metadata
from communication import compute_sample_capacities
from decoding import DEFAULT_TOP_N, decode_checkpoint
from experiment_config import DATA_DIR, K, NOISE_POWER, RESULTS_DIR

BATCH_SIZES = (32, 128)
SEEDS = (42, 123, 2026)
CHECKPOINT_NAME = "trained_model.pt"


def run_directory(server_root, batch_size, seed):
    return server_root / f"batch{batch_size}" / f"seed_{seed}"


def elapsed_seconds(server_root, batch_size):
    """Training time per seed, as recorded by run_server_experiments.py."""
    path = server_root / f"batch{batch_size}" / "seed_summary.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        return {int(row["seed"]): float(row["elapsed_seconds"]) for row in csv.DictReader(file)}


def evaluate_seed(checkpoint_path, H, H_flat, optimal):
    """Ratio to the full-search optimum under both decodings."""
    ratios = {}
    for top_n in (1, DEFAULT_TOP_N):
        powers = decode_checkpoint(checkpoint_path, H, joint_head=False, top_n=top_n)
        capacity = compute_sample_capacities(H_flat, powers, K, NOISE_POWER)
        ratios[top_n] = float(np.mean(capacity / optimal))
    return ratios


def collect(server_root, batch_sizes, seeds):
    H_flat = np.loadtxt(DATA_DIR / "H_test.dat")
    H = H_flat.reshape(-1, K, K)
    optimal = np.loadtxt(DATA_DIR / "label_test.dat")[:, 0]

    rows = []
    for batch_size in batch_sizes:
        timings = elapsed_seconds(server_root, batch_size)
        for seed in seeds:
            checkpoint = run_directory(server_root, batch_size, seed) / CHECKPOINT_NAME
            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"Missing {checkpoint}. Train it first; see the command in section 10 "
                    f"of PROJECT_PROGRESS.md."
                )
            ratios = evaluate_seed(checkpoint, H, H_flat, optimal)
            rows.append(
                {
                    "batch_size": batch_size,
                    "seed": seed,
                    "argmax_ratio": ratios[1],
                    "topn_ratio": ratios[DEFAULT_TOP_N],
                    "elapsed_seconds": timings.get(seed, float("nan")),
                }
            )
    return rows


def aggregate(rows, batch_sizes):
    summary = []
    for batch_size in batch_sizes:
        group = [row for row in rows if row["batch_size"] == batch_size]
        argmax = np.array([row["argmax_ratio"] for row in group])
        topn = np.array([row["topn_ratio"] for row in group])
        elapsed = np.array([row["elapsed_seconds"] for row in group])
        summary.append(
            {
                "batch_size": batch_size,
                "seeds": len(group),
                "argmax_mean": argmax.mean(),
                "argmax_std": argmax.std(ddof=1) if len(group) > 1 else 0.0,
                "topn_mean": topn.mean(),
                "topn_std": topn.std(ddof=1) if len(group) > 1 else 0.0,
                "elapsed_mean_seconds": np.nanmean(elapsed),
            }
        )
    return summary


def print_report(rows, summary):
    print()
    print(f"{'Batch':>6} {'Seed':>6} {'argmax':>10} {f'top-{DEFAULT_TOP_N}':>10} {'Time':>9}")
    print("-" * 46)
    for row in rows:
        print(
            f"{row['batch_size']:>6} {row['seed']:>6} "
            f"{row['argmax_ratio']:>9.2%} {row['topn_ratio']:>10.2%} "
            f"{row['elapsed_seconds']:>8.1f}s"
        )

    print()
    print(f"{'Batch':>6} {'argmax mean':>14} {'std':>9} {f'top-{DEFAULT_TOP_N} mean':>14} {'std':>9} {'Time':>9}")
    print("-" * 66)
    for row in summary:
        print(
            f"{row['batch_size']:>6} {row['argmax_mean']:>13.2%} {row['argmax_std']:>9.3%} "
            f"{row['topn_mean']:>13.2%} {row['topn_std']:>9.3%} "
            f"{row['elapsed_mean_seconds']:>8.1f}s"
        )

    if len(summary) == 2:
        low, high = summary
        print()
        print(f"batch {high['batch_size']} minus batch {low['batch_size']}")
        print(f"  argmax     {(high['argmax_mean'] - low['argmax_mean']) * 100:+.2f}pp")
        print(f"  top-{DEFAULT_TOP_N}     {(high['topn_mean'] - low['topn_mean']) * 100:+.2f}pp")
        speedup = low["elapsed_mean_seconds"] / high["elapsed_mean_seconds"]
        print(f"  training   {speedup:.1f}x faster")


def save_csv(rows, summary, output_dir):
    per_seed = output_dir / "batch_size_per_seed.csv"
    with per_seed.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {per_seed}")

    path = output_dir / "batch_size_summary.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-root", type=Path, default=Path("server_runs"))
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=list(BATCH_SIZES))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(exist_ok=True)

    rows = collect(args.server_root, args.batch_sizes, args.seeds)
    summary = aggregate(rows, args.batch_sizes)
    print_report(rows, summary)
    save_csv(rows, summary, args.output_dir)
    write_metadata(
        args.output_dir / "batch_size_metadata.json",
        "batch_size_comparison",
        {
            "batch_sizes": args.batch_sizes,
            "seeds": args.seeds,
            "top_n": DEFAULT_TOP_N,
            "method": "supervised_dnn",
        },
    )


if __name__ == "__main__":
    main()
