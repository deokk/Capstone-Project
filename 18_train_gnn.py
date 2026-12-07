"""Train one power-control model across several router counts.

The model is the graph network in `gnn.py`, whose weights do not depend on K.
That makes a question possible that the fixed-K scripts cannot even ask: train
on a range of router counts, then measure what happens at counts never seen
during training. The variable-K datasets are built so that K = 9 and K = 10
carry test labels only, which is exactly the held-out case.

Batches are drawn one K at a time. Samples sharing a router count also share a
tensor shape, so ordinary batched tensor operations work and no padding or
graph-batching library is needed. The model still never sees K as an input.

Evaluation reports both decodings. Independent argmax is what the earlier
scripts measured; top-N re-checks the best scoring vectors against real sum
capacity, and section 9.11 found that is where most of the apparent gap lived.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from decoding import DEFAULT_TOP_N, decode_scores
from fairness import (
    FAIR,
    OBJECTIVES,
    SUM,
    label_filename,
    sample_link_capacities,
    service_summary,
)
from experiment_config import NOISE_POWER, POWER_CANDIDATES, RANDOM_SEED, RESULTS_DIR
from communication import compute_sample_capacities
from gnn import PowerControlGNN, channel_statistics, count_parameters, normalize_channel
from training_utils import DEVICE_CHOICES, print_runtime, resolve_device, runtime_details, seed_everything

DEFAULT_DATA_ROOT = Path("data_variable")
DEFAULT_TRAIN_K = (4, 5, 6, 7, 8)
DEFAULT_EPOCHS = 60
DEFAULT_BATCH_SIZE = 64
LEARNING_RATE = 1e-3
PRINT_EVERY = 10
ON_THRESHOLD = 1e-5

# The tensors here are small: a batch is 64 samples of at most 10 routers, and
# the largest weight matrix is 192 x 64. Left alone, PyTorch starts one thread
# per core, and on a 96-core server the synchronisation between them costs far
# more than the arithmetic. Measured there: 159 threads burning 89 cores and
# still slower than eight threads on a laptop.
DEFAULT_THREADS = 8


def available_k(data_root):
    """Router counts present under the data root, smallest first."""
    return sorted(int(path.name[1:]) for path in data_root.glob("k[0-9][0-9]") if path.is_dir())


def load_split(data_root, k, split, objective=SUM):
    """Channels, and labels when that split was labelled for this objective."""
    directory = data_root / f"k{k:02d}"
    H = np.loadtxt(directory / f"H_{split}.dat").reshape(-1, k, k)

    label_path = directory / label_filename(objective, split)
    if not label_path.exists():
        return H, None
    labels = np.loadtxt(label_path)
    if labels.shape[1] != k + 1:
        raise ValueError(f"{label_path} must have {k + 1} columns.")
    return H, labels


def power_to_index(powers):
    """Nearest candidate index for every entry of a full-search power vector."""
    distances = np.abs(powers[..., np.newaxis] - POWER_CANDIDATES)
    indices = distances.argmin(axis=-1)
    if not np.allclose(POWER_CANDIDATES[indices], powers, atol=1e-8):
        raise ValueError("Label powers are not on the candidate grid.")
    return indices


def build_training_set(data_root, train_k, objective=SUM):
    """Per-K training tensors plus the scalar normalisation statistics.

    The statistics come from the training channels of every K pooled together,
    so one scaling serves all router counts.
    """
    channels, targets = {}, {}
    for k in train_k:
        H, labels = load_split(data_root, k, "train", objective)
        if labels is None:
            raise FileNotFoundError(
                f"K = {k} has no {objective} training labels "
                f"({label_filename(objective, 'train')}). Lower --train-k, regenerate "
                f"with a higher --full-label-max-k, or run 24_relabel_fair.py."
            )
        channels[k] = H
        targets[k] = power_to_index(labels[:, 1:])

    mean, std = channel_statistics(np.concatenate([H.reshape(-1) for H in channels.values()]))
    tensors = {
        k: (torch.tensor(channels[k], dtype=torch.float32),
            torch.tensor(targets[k], dtype=torch.long))
        for k in train_k
    }
    return tensors, mean, std


def iterate_batches(tensors, batch_size, generator):
    """Shuffled batches, each holding one router count."""
    batches = []
    for k, (H, target) in tensors.items():
        order = torch.randperm(len(H), generator=generator)
        for start in range(0, len(H), batch_size):
            index = order[start:start + batch_size]
            batches.append((H[index], target[index]))

    for position in torch.randperm(len(batches), generator=generator).tolist():
        yield batches[position]


def train(model, tensors, mean, std, device, epochs, batch_size, seed):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_samples = 0.0, 0

        for H_batch, target_batch in iterate_batches(tensors, batch_size, generator):
            H_batch = H_batch.to(device)
            target_batch = target_batch.to(device)

            optimizer.zero_grad()
            logits = model(normalize_channel(H_batch, mean, std))
            loss = criterion(
                logits.reshape(-1, logits.shape[-1]), target_batch.reshape(-1)
            )
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(H_batch)
            total_samples += len(H_batch)

        if epoch == 1 or epoch % PRINT_EVERY == 0:
            print(f"Epoch {epoch:4d}/{epochs}  cross entropy {total_loss / total_samples:.6f}", flush=True)


def evaluate(model, data_root, k_values, mean, std, device, top_n, objective=SUM):
    """Ratio to the full-search optimum at every K, under both decodings.

    The ratio is taken in the quantity the operating point optimises. For sum
    capacity that is the capacity itself. For proportional fairness the natural
    one is the geometric mean of the link rates, exp(PF / K): it is positive,
    it is 1 only at the optimum, and unlike a ratio of log sums it does not
    change meaning when the objective value crosses zero.
    """
    model.eval()
    rows = []

    for k in k_values:
        H, labels = load_split(data_root, k, "test", objective)
        if labels is None:
            print(f"K = {k:2d}: test split has no labels, skipping")
            continue

        H_flat = H.reshape(len(H), -1)
        reference = quality(objective, H_flat, labels[:, 1:], k)
        with torch.no_grad():
            tensor = torch.tensor(H, dtype=torch.float32, device=device)
            scores = model(normalize_channel(tensor, mean, std)).cpu().numpy()

        ratios, service = {}, None
        for budget in (1, top_n):
            powers = decode_scores(scores, H_flat, joint_head=False, top_n=budget,
                                   objective=objective)
            ratios[budget] = float(np.mean(quality(objective, H_flat, powers, k) / reference))
            if budget == top_n:
                service = service_summary(sample_link_capacities(H_flat, powers, k))
            if budget == 1:
                active = float(np.mean((powers > ON_THRESHOLD).sum(axis=1)))

        rows.append(
            {
                "k": k,
                "argmax_ratio": ratios[1],
                "topn_ratio": ratios[top_n],
                "decoding_gain_pp": (ratios[top_n] - ratios[1]) * 100,
                "predicted_active": active,
                "optimal_active": float(np.mean((labels[:, 1:] > ON_THRESHOLD).sum(axis=1))),
                "sum_capacity": service["sum_capacity"],
                "weakest_link": service["weakest"],
                "useful_links": service["useful"],
            }
        )
    return rows


def quality(objective, H_flat, powers, k):
    """Positive, larger-is-better quantity to take ratios in.

    Sum capacity for the sum objective; the geometric mean of the link rates
    for proportional fairness, which is the same ordering as the PF value but
    stays positive so a ratio means something.
    """
    capacities = sample_link_capacities(H_flat, powers, k)
    if objective == SUM:
        return capacities.sum(axis=1)
    with np.errstate(divide="ignore"):
        return np.exp(np.where(capacities > 0, np.log(capacities), -np.inf).mean(axis=1))


def print_results(rows, train_k, top_n):
    print()
    print(f"{'K':>3} {'seen':>6} {'argmax':>9} {f'top-{top_n}':>9} {'gain':>9} {'active':>15}"
          f"   {'sum C':>7} {'weakest':>7} {'useful':>6}")
    print("-" * 82)
    for row in rows:
        seen = "train" if row["k"] in train_k else "held out"
        print(
            f"{row['k']:>3} {seen:>8} {row['argmax_ratio']:>8.2%} {row['topn_ratio']:>9.2%} "
            f"{row['decoding_gain_pp']:>+8.2f}pp "
            f"{row['predicted_active']:>6.2f} vs {row['optimal_active']:>4.2f}"
            f"   {row['sum_capacity']:>7.3f} {row['weakest_link']:>7.3f} {row['useful_links']:>6.2f}"
        )


def save_outputs(rows, output_dir, checkpoint, model, mean, std, details):
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "gnn_variable_k.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_mean": mean,
            "input_std": std,
            "power_candidates": POWER_CANDIDATES,
            "noise_power": NOISE_POWER,
            **details,
        },
        checkpoint,
    )
    print(f"Saved {checkpoint}")

    summary = output_dir / "gnn_variable_k_metadata.json"
    summary.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {summary}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--train-k", type=int, nargs="+", default=None,
                        help="Router counts to train on. Defaults to those with training labels.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--device", choices=DEVICE_CHOICES, default="auto")
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--objective", choices=OBJECTIVES, default=SUM,
                        help="최적화할 운영점. fair는 24_relabel_fair.py의 라벨이 필요하다")
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help="CPU threads for PyTorch. More is not faster here; see DEFAULT_THREADS.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data_root.exists():
        raise FileNotFoundError(
            f"{args.data_root} not found. Build it with 17_generate_variable_k.py first."
        )

    present = available_k(args.data_root)
    if not present:
        raise FileNotFoundError(f"No kNN directories under {args.data_root}.")

    train_k = args.train_k or [
        k for k in present if (args.data_root / f"k{k:02d}" / "label_train.dat").exists()
    ]
    if not train_k:
        raise FileNotFoundError("No router count has training labels.")

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.threads))
        print(f"torch threads: {torch.get_num_threads()}")

    seed_everything(args.seed)
    print_runtime(device)
    print(f"datasets: {present}")
    print(f"training on K = {train_k}, holding out K = {[k for k in present if k not in train_k]}")

    tensors, mean, std = build_training_set(args.data_root, train_k, args.objective)
    model = PowerControlGNN(num_candidates=len(POWER_CANDIDATES)).to(device)
    print(f"parameters: {count_parameters(model):,} (independent of K)")

    train(model, tensors, mean, std, device, args.epochs, args.batch_size, args.seed)
    rows = evaluate(model, args.data_root, present, mean, std, device, args.top_n,
                    args.objective)
    print_results(rows, train_k, args.top_n)

    save_outputs(
        rows,
        args.output_dir,
        args.output_dir / "gnn_model.pt",
        model,
        mean,
        std,
        {
            "train_k": train_k,
            "evaluated_k": [row["k"] for row in rows],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "objective": args.objective,
            "top_n": args.top_n,
            "parameters": count_parameters(model),
            "runtime": runtime_details(device),
        },
    )


if __name__ == "__main__":
    main()
