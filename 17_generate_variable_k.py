"""Generate channels and optimal labels for several router counts.

Everything so far fixes K at six. A model that is meant to work for any number
of routers has to be trained and tested on several, so this script produces one
dataset per K, each in the same file format the existing loaders expect.

Labelling is the expensive part, because exhaustive search costs
len(POWER_CANDIDATES) ** K per sample: about a millisecond at K = 6 and about
half a second at K = 10. It is also embarrassingly parallel across samples, so
the work is spread over worker processes. On a many-core server K = 10 drops
from hours to minutes.

The channel model itself is unchanged: routers and devices are dropped
uniformly in the same square and the gain is the same distance-based pathloss,
so a dataset here differs from `data/` only in how many routers it has.
"""

import os

# Must run before numpy is imported, here and in every spawned worker.
# NumPy's BLAS starts one thread per core on its own. Combined with one worker
# process per core that oversubscribes the machine badly: measured at K = 9,
# seven workers took eight times longer than one. Parallelism belongs at the
# process level here, because each sample is an independent search.
for _thread_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_variable, "1")

import argparse
import importlib.util
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from artifact_metadata import write_metadata
from experiment_config import (
    AREA_SIZE,
    MIN_DISTANCE,
    NOISE_POWER,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RANDOM_SEED,
    TEST_SAMPLE_COUNT,
    TRAIN_SAMPLE_COUNT,
)
from fullsearch import DEFAULT_CHUNK, FullSearch, action_count

DEFAULT_K_VALUES = (4, 5, 6, 7, 8)
DEFAULT_ROOT = Path("data_variable")
# Aim for several blocks per worker so the last one to finish does not hold up
# the rest. One block per worker would leave stragglers idle at the end.
BLOCKS_PER_WORKER = 4

# Set once per worker process so the candidate table is built a single time.
_SEARCH = None


def load_channel_model():
    """Reuse compute_channel_gain from 01; its filename starts with a digit."""
    spec = importlib.util.spec_from_file_location(
        "generate_H", Path(__file__).parent / "01_generate_H.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _init_worker(k, candidates, noise_power, table_budget_bytes):
    global _SEARCH
    _SEARCH = FullSearch(k, candidates, noise_power, table_budget_bytes=table_budget_bytes)


def _label_block(H_block):
    """Label a block of channels inside one worker process.

    Block at a time, not sample at a time: see FullSearch.best_many for why the
    loop order decides whether this parallelises at all.
    """
    return _SEARCH.best_many(H_block)


def label_dataset(H, k, workers, table_budget_bytes):
    """Optimal capacity and power vector for every channel in H.

    Returns an array whose row is [capacity, power_0 ... power_{k-1}], matching
    the layout 02_fullsearch_power.py writes.
    """
    block_size = max(1, len(H) // max(workers * BLOCKS_PER_WORKER, 1))
    blocks = [H[start:start + block_size] for start in range(0, len(H), block_size)]
    labels = np.zeros((len(H), k + 1))
    worker_args = (k, POWER_CANDIDATES, NOISE_POWER, table_budget_bytes)

    if workers <= 1:
        _init_worker(*worker_args)
        results = [_label_block(block) for block in blocks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=worker_args
        ) as pool:
            results = list(pool.map(_label_block, blocks))

    index = 0
    for capacities, powers in results:
        stop = index + len(capacities)
        labels[index:stop, 0] = capacities
        labels[index:stop, 1:] = powers
        index = stop
    return labels


def mixed_positions(rng, sample_count, k, radius_range, unconstrained_fraction):
    """Positions where each sample draws its own interference condition.

    With `radius_range = None` this is the original uniform placement, which
    leaves median link SIR near -12 dB. Otherwise a share of the samples keeps
    that placement and the rest pull each device inside a disc around its own
    router, with the radius drawn log-uniformly so small radii (high SIR) are
    represented as well as large ones.

    Mixing inside one file rather than building one dataset per condition means
    the training scripts need no changes: a batch simply contains a spread of
    interference conditions.
    """
    routers = rng.uniform(0.0, AREA_SIZE, size=(sample_count, k, 2))
    devices = rng.uniform(0.0, AREA_SIZE, size=(sample_count, k, 2))
    if radius_range is None:
        return routers, devices

    low, high = radius_range
    radii = np.exp(rng.uniform(np.log(low), np.log(high), size=sample_count))
    angle = rng.uniform(0.0, 2.0 * np.pi, size=(sample_count, k))
    # sqrt keeps the draw uniform over the disc area rather than crowding the centre.
    offset_radius = radii[:, np.newaxis] * np.sqrt(rng.uniform(0.0, 1.0, size=(sample_count, k)))
    offset = np.stack(
        [offset_radius * np.cos(angle), offset_radius * np.sin(angle)], axis=-1
    )
    paired = np.clip(routers + offset, 0.0, AREA_SIZE)

    constrained = rng.random(sample_count) >= unconstrained_fraction
    devices[constrained] = paired[constrained]
    return routers, devices


def generate_for_k(generate_H, k, args):
    """Write H, positions and labels for one router count."""
    data_dir = args.output_root / f"k{k:02d}"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Offset the seed by k so different router counts are independent draws
    # rather than the same layout with extra nodes appended.
    rng = np.random.default_rng(args.seed + 1000 * k)

    # Labelling the training split is what costs hours at large K, and only the
    # supervised DNN needs it. Above the cutoff the channels are still written,
    # so unsupervised training can use them, but only the test split is labelled
    # because that is what the ratio to the optimum is measured against.
    label_splits = {"train", "test"} if k <= args.full_label_max_k else {"test"}

    summary = {}
    for name, sample_count in (("train", args.train_samples), ("test", args.test_samples)):
        routers, devices = mixed_positions(
            rng, sample_count, k, args.pairing_radius_range, args.unconstrained_fraction
        )
        H = generate_H.compute_channel_gain(routers, devices, PATHLOSS_EXPONENT, MIN_DISTANCE)
        generate_H.check_channel_gain(H, sample_count, k)
        generate_H.save_dataset(name, H, routers, devices, data_dir)

        if name not in label_splits:
            summary[name] = {"samples": sample_count, "labelled": False}
            print(f"  {name:<5} {sample_count:>6} samples  (labels skipped)", flush=True)
            continue

        started = time.perf_counter()
        labels = label_dataset(
            H, k, args.workers, int(args.table_budget_mb * 1024 * 1024)
        )
        elapsed = time.perf_counter() - started
        np.savetxt(data_dir / f"label_{name}.dat", labels)

        active = float(np.mean((labels[:, 1:] > 1e-5).sum(axis=1)))
        summary[name] = {
            "samples": sample_count,
            "labelled": True,
            "seconds": elapsed,
            "average_optimum": float(labels[:, 0].mean()),
            "average_active_routers": active,
        }
        print(
            f"  {name:<5} {sample_count:>6} samples  {elapsed:>7.1f}s  "
            f"optimum {labels[:, 0].mean():.4f}  active {active:.2f}/{k}",
            flush=True,
        )

    write_metadata(
        data_dir / "channel_metadata.json",
        "variable_k_dataset",
        {
            "k": k,
            "action_count": action_count(k, POWER_CANDIDATES),
            "pairing_radius_range": args.pairing_radius_range,
            "unconstrained_fraction": (
                args.unconstrained_fraction if args.pairing_radius_range else None
            ),
            "files": sorted(
                ["H_train.dat", "H_test.dat", "positions_train.dat", "positions_test.dat"]
                + [f"label_{name}.dat" for name, info in summary.items() if info["labelled"]]
            ),
            "splits": summary,
        },
    )
    return summary


# Single-core seconds per sample, measured on an 8-core laptop with one BLAS
# thread. The cost grows faster than the action count alone, because the
# candidate table stops fitting in cache, so the measured points are used
# directly and anything between them is scaled from the nearest measured K
# below. A different CPU will differ; --dry-run is a planning aid, not a promise.
#
# Workers do not multiply this cleanly. Large-K search is limited by memory
# bandwidth rather than arithmetic, and on the test machine four workers gave
# about 1.9x over one while seven gave slightly less. Benchmark the server with
# a small --test-samples run before committing to a long job.
MEASURED_SECONDS_PER_SAMPLE = {6: 0.0008, 7: 0.0046, 8: 0.0255, 9: 0.1421, 10: 0.9544}
# Four workers gave 1.77x on the test machine, so each extra worker returned
# about a quarter of a core. A server with more memory channels should do
# better; --benchmark measures it instead of guessing.
ASSUMED_PARALLEL_EFFICIENCY = 0.3


def estimate_seconds_per_sample(k):
    """Rough single-core cost per sample. A different CPU will differ."""
    if k in MEASURED_SECONDS_PER_SAMPLE:
        return MEASURED_SECONDS_PER_SAMPLE[k]

    below = [measured for measured in MEASURED_SECONDS_PER_SAMPLE if measured <= k]
    reference = max(below) if below else min(MEASURED_SECONDS_PER_SAMPLE)
    scale = action_count(k, POWER_CANDIDATES) / action_count(reference, POWER_CANDIDATES)
    return MEASURED_SECONDS_PER_SAMPLE[reference] * scale


def table_megabytes(k):
    """Memory one worker holds if it precomputes the whole candidate table."""
    return action_count(k, POWER_CANDIDATES) * k * 8 / (1024 * 1024)


def worker_megabytes(k, table_budget_mb):
    """Memory one worker actually holds, table path or chunked path."""
    full_table = table_megabytes(k)
    if full_table <= table_budget_mb:
        return full_table
    return DEFAULT_CHUNK * k * 8 / (1024 * 1024)


def print_plan(args):
    """Show the cost and peak memory before committing to a long run."""
    print(f"workers: {args.workers}   table budget: {args.table_budget_mb} MB per worker")
    print(f"{'K':>3} {'actions':>14} {'labelled':>12} {'estimated':>12} {'peak RAM':>10}")
    print("-" * 56)

    total_seconds = 0.0
    for k in sorted(args.k_values):
        full = k <= args.full_label_max_k
        samples = args.train_samples + args.test_samples if full else args.test_samples
        effective_workers = 1 + (max(args.workers, 1) - 1) * ASSUMED_PARALLEL_EFFICIENCY
        seconds = estimate_seconds_per_sample(k) * samples / effective_workers
        total_seconds += seconds
        peak_gb = worker_megabytes(k, args.table_budget_mb) * args.workers / 1024

        print(
            f"{k:>3} {action_count(k, POWER_CANDIDATES):>14,} "
            f"{('train+test' if full else 'test only'):>12} "
            f"{seconds / 60:>9.1f} min {peak_gb:>7.1f} GB"
        )
    print(f"{'':>3} {'':>14} {'total':>12} {total_seconds / 60:>9.1f} min")
    print(
        f"\nTimes assume each extra worker returns {ASSUMED_PARALLEL_EFFICIENCY:.0%} of a core, "
        f"measured on a laptop.\nRun --benchmark to measure this machine before a long job."
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(DEFAULT_K_VALUES))
    parser.add_argument("--train-samples", type=int, default=TRAIN_SAMPLE_COUNT)
    parser.add_argument("--test-samples", type=int, default=TEST_SAMPLE_COUNT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Worker processes for labelling. 1 disables multiprocessing.",
    )
    parser.add_argument(
        "--full-label-max-k",
        type=int,
        default=8,
        help="Above this K only the test split is labelled; training channels are still written.",
    )
    parser.add_argument(
        "--pairing-radius-range",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        default=None,
        help="Mix interference conditions: draw each sample's device-to-router radius "
             "log-uniformly from this range. Omit for the original uniform placement.",
    )
    parser.add_argument(
        "--unconstrained-fraction",
        type=float,
        default=0.25,
        help="Share of samples that keep uniform placement when mixing.",
    )
    parser.add_argument(
        "--table-budget-mb",
        type=float,
        default=256.0,
        help="Per worker. Above this the search runs in chunks instead of precomputing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the estimated cost and peak memory per K, then exit.",
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        nargs="+",
        metavar="WORKERS",
        help="Time these worker counts on a small sample, then exit. "
             "Large-K search is bandwidth bound, so more workers is not always faster.",
    )
    return parser.parse_args()


def benchmark_workers(args):
    """Time a short labelling run at each worker count, to size the real job."""
    generate_H = load_channel_model()
    k = max(args.k_values)
    samples = args.test_samples
    rng = np.random.default_rng(args.seed)
    routers = rng.uniform(0.0, AREA_SIZE, size=(samples, k, 2))
    devices = rng.uniform(0.0, AREA_SIZE, size=(samples, k, 2))
    H = generate_H.compute_channel_gain(routers, devices, PATHLOSS_EXPONENT, MIN_DISTANCE)
    budget = int(args.table_budget_mb * 1024 * 1024)

    print(f"\nK = {k}, {samples} samples per trial")
    print(f"{'workers':>8} {'elapsed':>10} {'per sample':>12} {'speedup':>9}")
    print("-" * 42)

    baseline = None
    for workers in args.benchmark:
        started = time.perf_counter()
        label_dataset(H, k, workers, budget)
        elapsed = time.perf_counter() - started
        baseline = baseline or elapsed
        print(
            f"{workers:>8} {elapsed:>9.1f}s {elapsed / samples * 1000:>10.1f}ms "
            f"{baseline / elapsed:>8.2f}x"
        )


def main():
    args = parse_args()
    if any(k < 2 for k in args.k_values):
        raise ValueError("k-values must be at least 2.")

    if args.benchmark:
        benchmark_workers(args)
        return

    print_plan(args)
    if args.dry_run:
        return

    generate_H = load_channel_model()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for k in sorted(args.k_values):
        print(f"\n=== K = {k} ===", flush=True)
        generate_for_k(generate_H, k, args)

    print(f"\nSaved datasets under {args.output_root}")


if __name__ == "__main__":
    main()
