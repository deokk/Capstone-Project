"""Combine several single-seed GNN runs into one mean/std table.

`18_train_gnn.py` writes one `gnn_variable_k.csv` per run, so a three-seed
repetition leaves three directories.  This script averages them per router
count K and reports the spread, which is what tells us whether a difference
between two router counts is a real effect or just training noise.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path


# Columns averaged across seeds.  `k` is the key, not a measurement.
METRICS = [
    "argmax_ratio",
    "topn_ratio",
    "decoding_gain_pp",
    "predicted_active",
    "optimal_active",
]


def read_run(directory):
    """Read one run's per-K rows plus the seed that produced them."""
    rows = {}
    with (directory / "gnn_variable_k.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            rows[int(row["k"])] = {name: float(row[name]) for name in METRICS}

    seed = None
    metadata = directory / "gnn_variable_k_metadata.json"
    if metadata.exists():
        seed = json.loads(metadata.read_text(encoding="utf-8")).get("seed")
    return seed, rows


def check_runs(runs):
    """Refuse to average runs that are not actually independent repetitions."""
    seeds = [seed for seed, _ in runs]
    known = [seed for seed in seeds if seed is not None]
    if len(set(known)) != len(known):
        raise SystemExit(f"같은 seed가 중복됐습니다: {seeds}")

    router_counts = [tuple(sorted(rows)) for _, rows in runs]
    if len(set(router_counts)) != 1:
        raise SystemExit(f"평가한 K가 서로 다릅니다: {router_counts}")

    # Training is deterministic given a seed, so two runs of the SAME seed on
    # the same data are expected to match bit for bit - that is a reproducibility
    # check, not a mistake.  Two DIFFERENT seeds landing on identical numbers is
    # the anomaly, and it means the seed never reached the training loop.
    first_seed, first_rows = runs[0]
    for seed, rows in runs[1:]:
        if rows == first_rows:
            raise SystemExit(
                f"seed {first_seed}와 {seed}의 결과가 완전히 같습니다. "
                "서로 다른 seed라면 나올 수 없는 결과이니, seed가 학습에 "
                "전달되지 않았는지 확인하세요."
            )
    return sorted(first_rows)


def summarise(runs, router_counts):
    rows = []
    for k in router_counts:
        record = {"k": k, "seeds": len(runs)}
        for name in METRICS:
            values = [run_rows[k][name] for _, run_rows in runs]
            record[f"{name}_mean"] = statistics.fmean(values)
            # Sample standard deviation: these are 3 draws from training noise.
            record[f"{name}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0
        rows.append(record)
    return rows


def write_summary(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_report(rows, seeds):
    print(f"seed {seeds} ({len(seeds)}회)")
    print(f"{'K':>3} {'argmax':>18} {'상위 N개':>18} {'디코딩 이득':>16} {'예측 활성':>14}")
    for row in rows:
        print(
            f"{row['k']:>3} "
            f"{row['argmax_ratio_mean']:>9.2%} ±{row['argmax_ratio_std']:>6.2%} "
            f"{row['topn_ratio_mean']:>9.2%} ±{row['topn_ratio_std']:>6.2%} "
            f"{row['decoding_gain_pp_mean']:>8.3f}p ±{row['decoding_gain_pp_std']:>5.3f} "
            f"{row['predicted_active_mean']:>7.3f} ±{row['predicted_active_std']:>5.3f}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+",
                        help="18_train_gnn.py의 --output-dir 들 (seed마다 하나)")
    parser.add_argument("--output", type=Path, default=Path("results/gnn_variable_k_3seed.csv"))
    args = parser.parse_args()

    runs = [read_run(directory) for directory in args.run_dirs]
    router_counts = check_runs(runs)
    rows = summarise(runs, router_counts)
    write_summary(rows, args.output)
    print_report(rows, [seed for seed, _ in runs])
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
