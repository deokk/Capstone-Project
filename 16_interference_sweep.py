"""Check whether the decoding loss survives when interference gets weaker.

Section 9.6 measured the loss from independent per-router argmax at one
operating point: devices dropped anywhere in the area, which leaves the median
link SIR at about -12.3 dB. That is a heavily interference-limited network, and
it is exactly where joint selection should matter most. The open question in
9.10 is whether the same loss appears when interference is mild.

This script sweeps the one knob that moves link SIR cleanly: how far a device
may sit from the router that serves it. With no constraint a device is as likely
to be next to an interferer as to its own router. Pulling it inside a radius
raises the wanted signal while the interferers stay spread over the whole area,
so the SIR rises without touching the path-loss model.

For every operating point it regenerates channels, recomputes full-search
labels, retrains the two DNNs on that distribution, and reports what each
decoding reaches. Retraining matters: a model trained on one SIR regime and
tested on another would confound the question with a distribution shift.
"""

import argparse
import csv
import json
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "capstone-matplotlib-cache")
)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from artifact_metadata import write_metadata
from communication import compute_sample_capacities
from decoding import DEFAULT_TOP_N, decode_checkpoint
from figure_style import use_korean_font
from experiment_config import (
    AREA_SIZE,
    FIGURES_DIR,
    K,
    MIN_DISTANCE,
    NOISE_POWER,
    PATHLOSS_EXPONENT,
    RANDOM_SEED,
    RESULTS_DIR,
    TEST_SAMPLE_COUNT,
    TRAIN_SAMPLE_COUNT,
)

# None keeps the original setting: a device may land anywhere in the area.
PAIRING_RADII = (None, 25.0, 15.0, 8.0)
SWEEP_ROOT = Path("sweep_runs") / "interference"
# The unsupervised script trains on a continuous relaxation, so its result file
# also records the soft capacity. Comparing that against the rounded (argmax)
# capacity separates the rounding loss from the joint-selection loss.
METHODS = (
    ("Supervised DNN", "03_train_dnn.py", "trained_model.pt", None, None),
    ("Unsupervised DNN", "04_train_unsupervised_dnn.py", "unsupervised_model.pt",
     "unsupervised_result.dat", 2),
)


def load_channel_model():
    """Reuse compute_channel_gain from 01; its filename starts with a digit."""
    spec = importlib.util.spec_from_file_location(
        "generate_H", Path(__file__).parent / "01_generate_H.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paired_positions(rng, sample_count, pairing_radius, router_count=K):
    """Place routers uniformly, then each device near the router it is paired with.

    `pairing_radius = None` reproduces the original uniform placement. Otherwise
    the device is drawn uniformly inside a disc of that radius around its own
    router, which raises the wanted signal without changing the interferers.

    `router_count` defaults to the configured K; pass it explicitly to build the
    same geometry at another router count.
    """
    shape = (sample_count, router_count, 2)
    routers = rng.uniform(0.0, AREA_SIZE, size=shape)
    if pairing_radius is None:
        return routers, rng.uniform(0.0, AREA_SIZE, size=shape)

    angle = rng.uniform(0.0, 2.0 * np.pi, size=(sample_count, router_count))
    # sqrt keeps the draw uniform over the disc area rather than crowding the centre.
    radius = pairing_radius * np.sqrt(rng.uniform(0.0, 1.0, size=(sample_count, router_count)))
    offset = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
    return routers, np.clip(routers + offset, 0.0, AREA_SIZE)


def median_link_sir_db(H):
    """Median over links of wanted power divided by the interference it sees."""
    wanted = np.diagonal(H, axis1=1, axis2=2)
    interference = H.sum(axis=2) - wanted
    return float(np.median(10.0 * np.log10(wanted / interference)))


def dataset_is_ready(data_dir, pairing_radius, seed):
    """True when this operating point was already generated and labelled with this seed.

    A seed repetition only re-trains the models, so the channels and the
    full-search labels from the first run are reused as they are. That keeps
    the comparison between training seeds free of data variation.
    """
    metadata_path = data_dir / "channel_metadata.json"
    if not metadata_path.exists() or not (data_dir / "label_test.dat").exists():
        return False
    details = json.loads(metadata_path.read_text(encoding="utf-8")).get("details", {})
    return details.get("pairing_radius") == pairing_radius and details.get("data_seed", RANDOM_SEED) == seed


def build_dataset(generate_H, data_dir, pairing_radius, seed):
    """Write H and positions for one operating point, then label them by full search."""
    if dataset_is_ready(data_dir, pairing_radius, seed):
        details = json.loads((data_dir / "channel_metadata.json").read_text(encoding="utf-8"))["details"]
        print("  reusing existing channels and labels", flush=True)
        return details["median_link_sir_db"]
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    channels = {}
    for name, sample_count in (("train", TRAIN_SAMPLE_COUNT), ("test", TEST_SAMPLE_COUNT)):
        routers, devices = paired_positions(rng, sample_count, pairing_radius)
        H = generate_H.compute_channel_gain(routers, devices, PATHLOSS_EXPONENT, MIN_DISTANCE)
        generate_H.check_channel_gain(H, sample_count, K)
        generate_H.save_dataset(name, H, routers, devices, data_dir)
        channels[name] = H

    write_metadata(
        data_dir / "channel_metadata.json",
        "channel_data",
        {
            "files": ["H_train.dat", "H_test.dat", "positions_train.dat", "positions_test.dat"],
            "pairing_radius": pairing_radius,
            "data_seed": seed,
            "median_link_sir_db": median_link_sir_db(channels["test"]),
        },
    )
    run(["02_fullsearch_power.py", "--data-dir", str(data_dir)])
    return median_link_sir_db(channels["test"])


def run(arguments):
    subprocess.run([sys.executable] + arguments, check=True, stdout=subprocess.DEVNULL)


def train_and_evaluate(data_dir, output_dir, epochs, seed, batch_size):
    """Train each DNN on this operating point and read both decodings back."""
    H_flat = np.loadtxt(data_dir / "H_test.dat")
    H = H_flat.reshape(-1, K, K)
    optimal = np.loadtxt(data_dir / "label_test.dat")[:, 0]

    results = {}
    for name, script, checkpoint, result_file, soft_column in METHODS:
        run([
            script,
            "--data-dir", str(data_dir),
            "--output-dir", str(output_dir),
            "--device", "cpu",
            "--seed", str(seed),
            "--batch-size", str(batch_size),
            "--epochs", str(epochs),
        ])
        ratios = {}
        for top_n in (1, DEFAULT_TOP_N):
            powers = decode_checkpoint(output_dir / checkpoint, H, joint_head=False, top_n=top_n)
            capacity = compute_sample_capacities(H_flat, powers, K, NOISE_POWER)
            ratios[top_n] = float(np.mean(capacity / optimal))

        ratios["soft"] = None
        if result_file is not None:
            table = np.loadtxt(output_dir / result_file)
            ratios["soft"] = float(np.mean(table[:, soft_column] / table[:, 1]))
        results[name] = ratios

    optimal_active = float(np.mean((np.loadtxt(data_dir / "label_test.dat")[:, 1:] > 1e-5).sum(axis=1)))
    return results, optimal_active


def sweep(args):
    generate_H = load_channel_model()
    rows = []

    for pairing_radius in args.pairing_radii:
        label = "제약 없음" if pairing_radius is None else f"{pairing_radius:g} m"
        point_dir = args.sweep_root / ("uniform" if pairing_radius is None else f"r{pairing_radius:g}")
        # Channels are shared between training seeds; only the model outputs are per seed.
        data_dir = point_dir / "data"
        output_dir = point_dir / ("results" if args.seed == RANDOM_SEED else f"results_seed{args.seed}")

        print(f"\n=== pairing radius {label} ===", flush=True)
        sir_db = build_dataset(generate_H, data_dir, pairing_radius, args.data_seed)
        print(f"median link SIR {sir_db:+.1f} dB", flush=True)

        results, optimal_active = train_and_evaluate(
            data_dir, output_dir, args.epochs, args.seed, args.batch_size
        )
        for method, ratios in results.items():
            rows.append(
                {
                    "pairing_radius": "" if pairing_radius is None else pairing_radius,
                    "median_link_sir_db": sir_db,
                    "optimal_active_routers": optimal_active,
                    "method": method,
                    "argmax_ratio": ratios[1],
                    "topn_ratio": ratios[DEFAULT_TOP_N],
                    "soft_ratio": "" if ratios["soft"] is None else ratios["soft"],
                    "decoding_gain_pp": (ratios[DEFAULT_TOP_N] - ratios[1]) * 100,
                    "rounding_loss_pp": (
                        "" if ratios["soft"] is None else (ratios["soft"] - ratios[1]) * 100
                    ),
                }
            )
            print(
                f"  {method:<18} argmax {ratios[1]:.2%} -> "
                f"top-{DEFAULT_TOP_N} {ratios[DEFAULT_TOP_N]:.2%} "
                f"({(ratios[DEFAULT_TOP_N] - ratios[1]) * 100:+.2f}pp)",
                flush=True,
            )
    return rows


def print_report(rows):
    print()
    print(
        f"{'SIR':>9} {'활성':>6} {'방법':<18} {'argmax':>9} {f'top-{DEFAULT_TOP_N}':>9} "
        f"{'디코딩이득':>11} {'soft':>9} {'반올림손실':>11}"
    )
    print("-" * 90)
    for row in rows:
        soft = f"{row['soft_ratio']:.2%}" if row["soft_ratio"] != "" else "-"
        rounding = f"{row['rounding_loss_pp']:+.2f}pp" if row["rounding_loss_pp"] != "" else "-"
        print(
            f"{row['median_link_sir_db']:>+8.1f}dB {row['optimal_active_routers']:>6.2f} "
            f"{row['method']:<18} {row['argmax_ratio']:>8.2%} {row['topn_ratio']:>9.2%} "
            f"{row['decoding_gain_pp']:>+10.2f}pp {soft:>9} {rounding:>11}"
        )


def save_outputs(rows, output_dir):
    path = output_dir / "interference_sweep.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")


def save_figure(rows):
    """Two losses move in opposite directions as interference weakens.

    Left: where each method lands. Right: the two losses separated. The
    joint-selection loss is what top-N decoding removes, and it fades as the
    routers stop interfering. The rounding loss belongs only to the
    unsupervised model, which optimises a continuous relaxation and then has to
    round it back onto the discrete candidates; that one grows instead.
    """
    use_korean_font()
    colors = {"Supervised DNN": "#1d4ed8", "Unsupervised DNN": "#b45309"}

    def series(method, key):
        group = sorted((row for row in rows if row["method"] == method),
                       key=lambda row: row["median_link_sir_db"])
        sir = [row["median_link_sir_db"] for row in group]
        values = [row[key] for row in group]
        return sir, values

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))
    left, right = axes

    for method in sorted({row["method"] for row in rows}):
        color = colors.get(method, "#5b6472")
        sir, argmax = series(method, "argmax_ratio")
        _, topn = series(method, "topn_ratio")
        left.plot(sir, [v * 100 for v in argmax], "o--", color=color, alpha=0.55,
                  label=f"{method} · argmax")
        left.plot(sir, [v * 100 for v in topn], "o-", color=color,
                  label=f"{method} · 상위 {DEFAULT_TOP_N}개")

    left.set_xlabel("링크 SIR 중앙값 (dB)")
    left.set_ylabel("완전탐색 대비 (%)")
    left.set_title("간섭이 약해질수록 두 디코딩이 만난다")
    left.grid(alpha=0.3)
    left.legend(fontsize=9, loc="lower left")

    # Plain hyphens: the Korean faces have no U+2212 glyph and would draw a box.
    sir, decoding = series("Supervised DNN", "decoding_gain_pp")
    right.plot(sir, decoding, "o-", color=colors["Supervised DNN"], linewidth=2,
               label="결합 선택 손실 (Supervised, 상위 10개 빼기 argmax)")
    sir_u, rounding = series("Unsupervised DNN", "rounding_loss_pp")
    right.plot(sir_u, rounding, "s-", color=colors["Unsupervised DNN"], linewidth=2,
               label="반올림 손실 (Unsupervised, soft 빼기 argmax)")

    right.axhline(0, color="#9aa6b4", linewidth=1)
    right.set_xlabel("링크 SIR 중앙값 (dB)")
    right.set_ylabel("손실 크기 (%p)")
    right.set_title("두 손실은 반대 방향으로 움직인다")
    right.grid(alpha=0.3)
    right.legend(fontsize=9, loc="upper center")

    figure.tight_layout()
    path = FIGURES_DIR / "interference_sweep.png"
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairing-radii", type=float, nargs="+", default=None,
                        help="Device-to-router radii in metres; 0 means no constraint.")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="Training seed. Repeat the sweep with several to measure spread.")
    parser.add_argument("--data-seed", type=int, default=RANDOM_SEED,
                        help="Seed for channel generation; keep it fixed across training seeds.")
    parser.add_argument("--sweep-root", type=Path, default=SWEEP_ROOT,
                        help="Where generated data and per-seed checkpoints are kept.")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--no-figure", action="store_true",
                        help="Skip the figure, e.g. for a seed repetition that is aggregated later.")
    parser.add_argument(
        "--figure-only",
        action="store_true",
        help="Redraw from the saved CSV instead of regenerating and retraining.",
    )
    args = parser.parse_args()
    if args.pairing_radii is None:
        args.pairing_radii = list(PAIRING_RADII)
    else:
        args.pairing_radii = [None if value <= 0 else value for value in args.pairing_radii]
    return args


def load_rows(output_dir):
    """Read a finished sweep back, so the figure can be redrawn without retraining."""
    numeric = {
        "median_link_sir_db", "optimal_active_routers", "argmax_ratio",
        "topn_ratio", "soft_ratio", "decoding_gain_pp", "rounding_loss_pp",
    }
    with (output_dir / "interference_sweep.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key in numeric:
            row[key] = float(row[key]) if row[key] != "" else ""
    return rows


def main():
    args = parse_args()
    args.output_dir.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    if args.figure_only:
        save_figure(load_rows(args.output_dir))
        return

    rows = sweep(args)
    print_report(rows)
    save_outputs(rows, args.output_dir)
    if not args.no_figure:
        save_figure(rows)
    write_metadata(
        args.output_dir / "interference_sweep_metadata.json",
        "interference_sweep",
        {
            "pairing_radii": [r if r is not None else "none" for r in args.pairing_radii],
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "data_seed": args.data_seed,
            "top_n": DEFAULT_TOP_N,
        },
    )


if __name__ == "__main__":
    main()
