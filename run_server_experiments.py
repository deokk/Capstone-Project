"""Run isolated repeat training jobs on a CUDA server or local CPU."""

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiment_config import RANDOM_SEED


TRAINING_SCRIPTS = {
    "supervised": "03_train_dnn.py",
    "unsupervised": "04_train_unsupervised_dnn.py",
    "dqn": "05_train_dqn.py",
    "branching_dqn": "05b_train_branching_dqn.py",
    "branching_dqn_diff": "05b_train_branching_dqn.py",
}

RESULT_SPECS = {
    "supervised": ("dnn_result.dat", 2, 3),
    "unsupervised": ("unsupervised_result.dat", 4, 5),
    "dqn": ("dqn_result.dat", 2, 3),
    "branching_dqn": ("branching_dqn_result.dat", 2, 3),
    "branching_dqn_diff": ("branching_dqn_diff_result.dat", 2, 3),
}

# Every DQN variant shares --dqn-episodes so the comparison stays budget-matched.
EPISODE_METHODS = ("dqn", "branching_dqn", "branching_dqn_diff")
EXTRA_ARGS = {"branching_dqn_diff": ["--reward", "difference"]}


def parse_args():
    parser = argparse.ArgumentParser(description="Run reproducible server training jobs.")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Use cuda on an H100 server; auto falls back to CPU when needed.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(TRAINING_SCRIPTS),
        default=list(TRAINING_SCRIPTS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[RANDOM_SEED])
    parser.add_argument("--output-root", type=Path, default=Path("server_runs"))
    parser.add_argument("--supervised-epochs", type=int, default=300)
    parser.add_argument("--unsupervised-epochs", type=int, default=200)
    parser.add_argument("--dqn-episodes", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use 1 DNN epoch and 1000 DQN episodes to verify the server setup.",
    )
    return parser.parse_args()


def method_command(args, method, seed, output_dir):
    command = [
        sys.executable,
        TRAINING_SCRIPTS[method],
        "--device",
        args.device,
        "--seed",
        str(seed),
        "--batch-size",
        str(args.batch_size),
        "--output-dir",
        str(output_dir),
    ]
    if method == "supervised":
        epochs = 1 if args.smoke_test else args.supervised_epochs
        command.extend(["--epochs", str(epochs)])
    elif method == "unsupervised":
        epochs = 1 if args.smoke_test else args.unsupervised_epochs
        command.extend(["--epochs", str(epochs)])
    else:
        episodes = 1000 if args.smoke_test else args.dqn_episodes
        command.extend(["--episodes", str(episodes)])

    command.extend(EXTRA_ARGS.get(method, []))
    return command


def read_metrics(method, output_dir):
    filename, capacity_column, ratio_column = RESULT_SPECS[method]
    result = np.atleast_2d(np.loadtxt(output_dir / filename))
    return {
        "average_capacity": float(np.mean(result[:, capacity_column])),
        "average_ratio": float(np.mean(result[:, ratio_column])),
    }


def write_summaries(output_root, runs):
    fields = [
        "method",
        "seed",
        "average_capacity",
        "average_ratio",
        "elapsed_seconds",
        "output_dir",
    ]
    with (output_root / "seed_summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(runs)

    aggregate_fields = [
        "method",
        "seed_count",
        "capacity_mean",
        "capacity_std",
        "ratio_mean",
        "ratio_std",
        "elapsed_mean_seconds",
    ]
    aggregate_rows = []
    for method in TRAINING_SCRIPTS:
        method_runs = [run for run in runs if run["method"] == method]
        if not method_runs:
            continue
        aggregate_rows.append(
            {
                "method": method,
                "seed_count": len(method_runs),
                "capacity_mean": np.mean([run["average_capacity"] for run in method_runs]),
                "capacity_std": np.std([run["average_capacity"] for run in method_runs]),
                "ratio_mean": np.mean([run["average_ratio"] for run in method_runs]),
                "ratio_std": np.std([run["average_ratio"] for run in method_runs]),
                "elapsed_mean_seconds": np.mean(
                    [run["elapsed_seconds"] for run in method_runs]
                ),
            }
        )

    with (output_root / "aggregate_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=aggregate_fields)
        writer.writeheader()
        writer.writerows(aggregate_rows)


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive.")

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_request": args.device,
        "smoke_test": args.smoke_test,
        "runs": [],
    }

    for seed in args.seeds:
        output_dir = args.output_root / f"seed_{seed}"
        output_dir.mkdir(parents=True, exist_ok=True)
        for method in args.methods:
            command = method_command(args, method, seed, output_dir)
            print(f"\nRunning {method}, seed={seed}", flush=True)
            started = time.perf_counter()
            subprocess.run(command, check=True)
            elapsed = time.perf_counter() - started
            run = {
                "method": method,
                "seed": seed,
                "output_dir": str(output_dir),
                "elapsed_seconds": elapsed,
            }
            run.update(read_metrics(method, output_dir))
            manifest["runs"].append(run)
            print(f"Finished {method} in {elapsed:.2f} seconds", flush=True)

    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path = args.output_root / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_summaries(args.output_root, manifest["runs"])
    print(f"\nSaved {manifest_path}")
    print(f"Saved {args.output_root / 'seed_summary.csv'}")
    print(f"Saved {args.output_root / 'aggregate_summary.csv'}")


if __name__ == "__main__":
    main()
