"""
Measure how much each method loses to independent per-router argmax.

Every method except the joint DQN produces one score per (router, power candidate)
pair and then picks each router's power independently. That decoding step cannot
express a joint choice such as "turn on exactly one of router 1 and router 2",
so the selected vector can be worse than what the scores already imply.

This script keeps the trained scores untouched and only replaces the decoding:
it ranks complete power vectors by the sum of their per-router scores, keeps the
top N, evaluates each one's real sum capacity, and reports the best. Only H is
used, never the full-search label, so the same procedure runs at deployment time.

The joint DQN already scores complete vectors, so it acts as the control: if the
loss really comes from independent argmax, the joint DQN should gain far less.
"""

import argparse
from pathlib import Path

import numpy as np

from artifact_metadata import write_metadata
from decoding import capacity_by_budget, load_scores
from experiment_config import DATA_DIR, RESULTS_DIR


TOP_N_VALUES = (1, 2, 5, 10, 20)
SEEDS = (42, 123, 2026)


def evaluate_checkpoint(checkpoint_path, H_flat, optimal, joint_head, top_n_values):
    """Sum capacity reached when the best of the top N candidates is selected."""
    scores = load_scores(checkpoint_path, H_flat, joint_head)
    capacities = capacity_by_budget(scores, H_flat, joint_head, top_n_values)
    return {n: float(np.mean(capacities[n] / optimal)) for n in top_n_values}


def method_specs(server_root):
    """Checkpoint paths per method, one entry per training seed."""
    full = server_root / "full"
    branching_50k = server_root / "branching_50k"
    branching_200k = server_root / "branching_200k"

    return [
        ("supervised_dnn", "-", [full / f"seed_{s}" / "trained_model.pt" for s in SEEDS], False),
        ("unsupervised_dnn", "-", [full / f"seed_{s}" / "unsupervised_model.pt" for s in SEEDS], False),
        ("joint_dqn", "50k", [full / f"seed_{s}" / "dqn_model.pt" for s in SEEDS], True),
        ("branching_global", "50k", [branching_50k / f"seed_{s}" / "branching_dqn_model.pt" for s in SEEDS], False),
        ("branching_diff", "50k", [branching_50k / f"seed_{s}" / "branching_dqn_diff_model.pt" for s in SEEDS], False),
        ("branching_global", "200k", [branching_200k / f"seed_{s}" / "branching_dqn_model.pt" for s in SEEDS], False),
        ("branching_diff", "200k", [branching_200k / f"seed_{s}" / "branching_dqn_diff_model.pt" for s in SEEDS], False),
    ]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-root", type=Path, default=Path("server_runs"))
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(exist_ok=True)

    H_flat = np.loadtxt(DATA_DIR / "H_test.dat")
    optimal = np.loadtxt(DATA_DIR / "label_test.dat")[:, 0]

    rows = []
    for method, episodes, paths, joint_head in method_specs(args.server_root):
        missing = [p for p in paths if not p.exists()]
        if missing:
            print(f"skip {method} ({episodes}): missing {missing[0]}")
            continue

        per_seed = [evaluate_checkpoint(p, H_flat, optimal, joint_head, TOP_N_VALUES) for p in paths]
        mean = {n: float(np.mean([r[n] for r in per_seed])) for n in TOP_N_VALUES}
        std = {n: float(np.std([r[n] for r in per_seed], ddof=1)) for n in TOP_N_VALUES}
        rows.append((method, episodes, len(paths), mean, std))

        ratios = " ".join(f"{mean[n]:7.2%}" for n in TOP_N_VALUES)
        print(f"{method:<18}{episodes:>5}  {ratios}   recovery {(mean[10] - mean[1]) * 100:+6.2f}pp")

    csv_path = args.output_dir / "topn_decoding_3seed.csv"
    header = ["method", "episodes", "seeds"]
    header += [f"top{n}_mean" for n in TOP_N_VALUES] + [f"top{n}_std" for n in TOP_N_VALUES]
    with csv_path.open("w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for method, episodes, seeds, mean, std in rows:
            values = [f"{mean[n]:.6f}" for n in TOP_N_VALUES] + [f"{std[n]:.6f}" for n in TOP_N_VALUES]
            f.write(",".join([method, episodes, str(seeds)] + values) + "\n")

    write_metadata(
        args.output_dir / "topn_decoding_metadata.json",
        "topn_decoding",
        {"files": [csv_path.name], "top_n_values": list(TOP_N_VALUES), "seeds": list(SEEDS)},
    )
    print(f"\nSaved {csv_path}")


if __name__ == "__main__":
    main()
