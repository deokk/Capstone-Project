"""Test the K-independent model well beyond the router counts it was trained on.

Section 9.15 trained on K = 4 to 8 and held out K = 9 and 10, which is only two
routers past the training range. The interesting question is what happens
further out, and there the exhaustive optimum is unavailable: it costs about
fifty minutes per sample at K = 15 and a hundred days at K = 20.

So two things change. The reference becomes the best vector a thorough local
search can find (`localsearch.py`), which reaches the exact optimum on every
tested sample at K = 10 while taking ten milliseconds instead of a second. And
the search is also seeded with the model's own answer, so the reported ratio is
an upper bound on what the model left behind rather than a guess.

Local search is reported as a method in its own right too. It is the obvious
classical alternative, and the honest question is not only whether the model
beats exhaustive search on speed but whether it beats a good heuristic.
"""

import argparse
import csv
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

from artifact_metadata import write_metadata
from communication import compute_capacity_for_powers
from decoding import DEFAULT_TOP_N, decode_scores
from experiment_config import (
    AREA_SIZE,
    FIGURES_DIR,
    MIN_DISTANCE,
    NOISE_POWER,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RANDOM_SEED,
    RESULTS_DIR,
)
from figure_style import use_korean_font
from gnn import PowerControlGNN, normalize_channel
from localsearch import DEFAULT_RESTARTS, best_effort

DEFAULT_K_VALUES = (6, 8, 10, 12, 15, 20)
DEFAULT_SAMPLES = 150
ON_THRESHOLD = 1e-5


def load_module(filename, name):
    """Import a sibling script whose filename starts with a digit."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_channel_model():
    return load_module("01_generate_H.py", "generate_H")


def make_channels(generate_H, sweep, routers, samples, pairing_radius, rng):
    """Channels at one router count, optionally with devices pulled in close.

    A pairing radius raises the wanted signal without touching the path-loss
    model, which is how section 9.13 moved link SIR. Combining it with a large
    router count is the case neither 9.16 nor 9.17 covered on its own: both axes
    outside what the model was trained on at the same time.
    """
    router_positions, device_positions = sweep.paired_positions(
        rng, samples, pairing_radius, routers
    )
    H = generate_H.compute_channel_gain(
        router_positions, device_positions, PATHLOSS_EXPONENT, MIN_DISTANCE
    )
    generate_H.check_channel_gain(H, samples, routers)
    return H



def require_sum_objective(checkpoint, script):
    """이 스크립트들은 합용량 기준으로만 디코딩한다.

    비례공정 모델을 넣으면 학습한 목적함수와 다른 기준으로 재채점하게 되어
    조용히 틀린 수치가 나온다. 막아 두는 편이 낫다.
    """
    objective = checkpoint.get("objective", "sum")
    if objective != "sum":
        raise SystemExit(
            f"{script}는 합용량 운영점 전용입니다. 이 체크포인트의 objective는 "
            f"'{objective}'입니다. 운영점별 평가는 18_train_gnn.py --objective 가 "
            f"출력하는 gnn_variable_k.csv를 쓰세요."
        )

def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = PowerControlGNN(num_candidates=len(POWER_CANDIDATES))
    require_sum_objective(checkpoint, __file__)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["input_mean"], checkpoint["input_std"], checkpoint.get("train_k")


def model_powers(model, H, mean, std, top_n):
    """Decoded power vectors and the time one sample takes, for both decodings."""
    H_flat = H.reshape(len(H), -1)
    tensor = torch.tensor(H, dtype=torch.float32)

    with torch.no_grad():
        # Warm up first: the very first forward pass of a process pays one-off
        # allocation costs that would otherwise land on whichever K runs first.
        model(normalize_channel(tensor[:1], mean, std))
        started = time.perf_counter()
        scores = model(normalize_channel(tensor, mean, std)).numpy()
        forward_ms = (time.perf_counter() - started) / len(H) * 1000

    powers, decode_ms = {}, {}
    for budget in (1, top_n):
        started = time.perf_counter()
        powers[budget] = decode_scores(scores, H_flat, joint_head=False, top_n=budget)
        decode_ms[budget] = (time.perf_counter() - started) / len(H) * 1000

    return powers, forward_ms, decode_ms


def evaluate_k(model, generate_H, sweep, routers, samples, mean, std, top_n, restarts,
               seed, pairing_radius):
    rng = np.random.default_rng(seed + routers)
    H = make_channels(generate_H, sweep, routers, samples, pairing_radius, rng)

    powers, forward_ms, decode_ms = model_powers(model, H, mean, std, top_n)
    capacities = {
        budget: np.array([capacity_for(H[i], powers[budget][i]) for i in range(samples)])
        for budget in powers
    }

    # Seed the search with the model's own answer, so the reference can only be
    # at least as good as the model and the ratio below is an upper bound on the
    # gap rather than an estimate of it.
    reference = np.empty(samples)
    reference_power = np.empty((samples, routers))
    search_only = np.empty(samples)
    search_ms = 0.0
    for index in range(samples):
        started = time.perf_counter()
        alone, alone_power = best_effort(H[index], routers, rng, restarts=restarts)
        search_ms += time.perf_counter() - started
        search_only[index] = alone

        seeded, seeded_power = best_effort(
            H[index], routers, rng, restarts=1,
            seeds=[powers[top_n][index], powers[1][index]],
        )
        if seeded > alone:
            reference[index], reference_power[index] = seeded, seeded_power
        else:
            reference[index], reference_power[index] = alone, alone_power
    search_ms = search_ms / samples * 1000

    return {
        "k": routers,
        "pairing_radius": "" if pairing_radius is None else pairing_radius,
        "median_link_sir_db": sweep.median_link_sir_db(H),
        "samples": samples,
        "argmax_ratio": float(np.mean(capacities[1] / reference)),
        "topn_ratio": float(np.mean(capacities[top_n] / reference)),
        "local_search_ratio": float(np.mean(search_only / reference)),
        "model_beats_search": float(np.mean(capacities[top_n] > search_only + 1e-9)),
        "predicted_active": float(np.mean((powers[top_n] > ON_THRESHOLD).sum(axis=1))),
        "reference_active": float(np.mean((reference_power > ON_THRESHOLD).sum(axis=1))),
        "model_ms": forward_ms + decode_ms[top_n],
        "local_search_ms": search_ms,
        "full_search_seconds": float(len(POWER_CANDIDATES) ** routers * 97.7e-9),
    }


def capacity_for(H, power):
    return float(compute_capacity_for_powers(H, power[np.newaxis, :], NOISE_POWER)[0])


def print_report(rows, train_k, top_n):
    print()
    print(
        f"{'K':>3} {'SIR':>9} {'seen':>9} {'argmax':>9} {f'top-{top_n}':>9} {'local':>9} "
        f"{'model ms':>9} {'local ms':>9} {'full search':>13}"
    )
    print("-" * 88)
    for row in rows:
        inside = train_k and row["k"] <= max(train_k)
        full = row["full_search_seconds"]
        full_text = (
            f"{full * 1000:.0f} ms" if full < 1
            else (f"{full:.0f} s" if full < 3600 else
                  (f"{full / 3600:.0f} h" if full < 86400 else f"{full / 86400:.0f} d"))
        )
        print(
            f"{row['k']:>3} {row['median_link_sir_db']:>+8.1f}dB "
            f"{'train' if inside else 'far out':>9} "
            f"{row['argmax_ratio']:>8.2%} {row['topn_ratio']:>9.2%} "
            f"{row['local_search_ratio']:>9.2%} "
            f"{row['model_ms']:>8.2f}ms {row['local_search_ms']:>8.1f}ms {full_text:>13}"
        )
    print()
    print("Ratios are against the best vector found, not a proven optimum.")
    for row in rows:
        condition = "제약 없음" if row["pairing_radius"] == "" else f"반경 {row['pairing_radius']:g}m"
        print(
            f"  K = {row['k']:>2} ({condition}): model active {row['predicted_active']:.2f}, "
            f"reference active {row['reference_active']:.2f}, "
            f"model beat plain local search on {row['model_beats_search']:.0%} of samples"
        )


def figure_path(output_dir, stem):
    """Name the figure after its output directory so runs do not overwrite each other."""
    suffix = "" if output_dir.resolve() == RESULTS_DIR.resolve() else f"_{output_dir.name}"
    return FIGURES_DIR / f"{stem}{suffix}.png"


def save_figure(rows, train_k, top_n, path):
    """Quality against the best vector found, and what each method costs.

    The two panels are the trade-off. On the left every method sits near the
    top, and the only visible separation is independent argmax falling away as K
    grows. On the right the cost axis is logarithmic and spans nine orders of
    magnitude, which is the actual argument for the model.
    """
    use_korean_font()
    k_values = [row["k"] for row in rows]
    boundary = max(train_k) if train_k else None

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    left, right = axes

    left.plot(k_values, [row["topn_ratio"] * 100 for row in rows], "o-",
              color="#1d4ed8", linewidth=2, label=f"GNN · 상위 {top_n}개")
    left.plot(k_values, [row["argmax_ratio"] * 100 for row in rows], "o--",
              color="#7c9fd4", label="GNN · 독립 argmax")
    left.plot(k_values, [row["local_search_ratio"] * 100 for row in rows], "s-",
              color="#b45309", label="국소 탐색 (고전 휴리스틱)")
    if boundary:
        left.axvline(boundary, color="#9aa6b4", linestyle=":", linewidth=1.4)
        # Above the lines, not below: the lower left corner holds the legend.
        left.text(boundary - 0.25, 100.07, "학습한 K →", fontsize=9.5,
                  color="#5b6472", ha="right", va="top")
    left.set_xlabel("라우터 수 K")
    left.set_ylabel("찾아낸 최선 대비 (%)")
    left.set_title("학습 범위를 벗어나도 유지된다")
    left.set_ylim(98.8, 100.12)
    left.grid(alpha=0.3)
    left.legend(fontsize=9, loc="lower left")

    right.semilogy(k_values, [row["full_search_seconds"] * 1000 for row in rows], "o-",
                   color="#dc2626", linewidth=2, label="완전탐색")
    right.semilogy(k_values, [row["local_search_ms"] for row in rows], "s-",
                   color="#b45309", linewidth=2, label="국소 탐색")
    right.semilogy(k_values, [row["model_ms"] for row in rows], "o-",
                   color="#1d4ed8", linewidth=2, label="GNN + 상위 10개 디코딩")
    right.set_xlabel("라우터 수 K")
    right.set_ylabel("샘플당 시간 (ms, 로그 축)")
    right.set_title("비용은 아홉 자릿수까지 갈린다")
    right.grid(alpha=0.3, which="both")
    right.legend(fontsize=9, loc="upper left")

    last = rows[-1]
    right.annotate(
        f"K={last['k']}: {last['local_search_ms'] / last['model_ms']:.0f}배 차이",
        xy=(last["k"], last["model_ms"]), textcoords="offset points", xytext=(-105, 18),
        fontsize=9.5, color="#1d4ed8",
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "linewidth": 1.2},
    )

    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path}")


def load_rows(output_dir):
    """Read a finished run back, so the figure can be redrawn without recomputing."""
    with (output_dir / "extrapolation.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key, value in row.items():
            row[key] = int(value) if key in ("k", "samples") else float(value)
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RESULTS_DIR / "gnn_model.pt")
    parser.add_argument("--figure-only", action="store_true",
                        help="Redraw from the saved CSV instead of re-evaluating.")
    parser.add_argument("--k-values", type=int, nargs="+", default=list(DEFAULT_K_VALUES))
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--restarts", type=int, default=DEFAULT_RESTARTS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--pairing-radii", type=float, nargs="+", default=None,
                        help="Device-to-router radii in metres; 0 means no constraint. "
                             "Several values sweep interference alongside router count.")
    args = parser.parse_args()
    if args.pairing_radii is None:
        args.pairing_radii = [None]
    else:
        args.pairing_radii = [None if value <= 0 else value for value in args.pairing_radii]
    return args


def main():
    args = parse_args()
    torch.set_num_threads(4)
    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"{args.checkpoint} not found. Train it with 18_train_gnn.py, or copy the "
            f"server checkpoint into {args.checkpoint.parent}."
        )

    if args.figure_only:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        FIGURES_DIR.mkdir(exist_ok=True)
        save_figure(load_rows(args.output_dir), checkpoint.get("train_k"), args.top_n,
                    figure_path(args.output_dir, "extrapolation"))
        return

    model, mean, std, train_k = load_model(args.checkpoint)
    generate_H = load_channel_model()
    sweep = load_module("16_interference_sweep.py", "interference_sweep")
    print(f"checkpoint trained on K = {train_k}")
    print(f"evaluating K = {sorted(args.k_values)} with {args.samples} samples each")

    rows = []
    for pairing_radius in args.pairing_radii:
        for routers in sorted(args.k_values):
            started = time.perf_counter()
            row = evaluate_k(
                model, generate_H, sweep, routers, args.samples, mean, std,
                args.top_n, args.restarts, args.seed, pairing_radius,
            )
            rows.append(row)
            label = "uniform" if pairing_radius is None else f"r={pairing_radius:g}"
            print(
                f"  K = {routers:>2} {label:>9}  SIR {row['median_link_sir_db']:+.1f}dB  "
                f"top-{args.top_n} {row['topn_ratio']:.2%}  "
                f"({time.perf_counter() - started:.0f}s)",
                flush=True,
            )

    print_report(rows, train_k, args.top_n)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    path = args.output_dir / "extrapolation.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")
    save_figure(rows, train_k, args.top_n, figure_path(args.output_dir, "extrapolation"))

    write_metadata(
        args.output_dir / "extrapolation_metadata.json",
        "extrapolation",
        {
            "train_k": train_k,
            "k_values": sorted(args.k_values),
            "samples": args.samples,
            "restarts": args.restarts,
            "top_n": args.top_n,
            "reference": "multi-restart local search with single and pair moves",
        },
    )


if __name__ == "__main__":
    main()
