"""Test the trained model on interference conditions it never saw.

The K-independent model learned from one channel distribution: routers and
devices dropped anywhere in the square, which leaves the median link SIR near
-12.3 dB. Section 9.16 pushed it to router counts far outside the training
range and it held. This asks the other question. A deployment would not get to
choose its interference conditions, so what happens when the geometry changes
rather than the node count?

The knob is the one section 9.13 used: how far a device may sit from the router
serving it. Pulling devices closer raises the wanted signal without touching the
path-loss model, moving median link SIR from -12.3 dB up past +17 dB. That
sweep already showed the optimum itself changes character, activating 1.4 of 6
routers at the low end and far more at the high end, so a model that merely
memorised "switch almost everything off" should fall apart here.

Nothing is retrained. Section 9.13 retrained at each operating point precisely
to avoid confounding decoding with distribution shift; here the shift is the
subject, so the same weights face every condition. The reference is the exact
full-search optimum, which stays affordable at these router counts.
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
from communication import compute_sample_capacities
from decoding import DEFAULT_TOP_N, decode_scores
from experiment_config import (
    FIGURES_DIR,
    MIN_DISTANCE,
    NOISE_POWER,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RANDOM_SEED,
    RESULTS_DIR,
)
from figure_style import use_korean_font
from fullsearch import FullSearch
from gnn import PowerControlGNN, normalize_channel
from localsearch import best_effort

DEFAULT_K_VALUES = (6, 10)
# None is the training condition: devices anywhere in the square.
DEFAULT_RADII = (None, 25.0, 15.0, 8.0)
DEFAULT_SAMPLES = {6: 200, 10: 100}
ON_THRESHOLD = 1e-5


def load_module(filename, name):
    """Import a sibling script whose filename starts with a digit."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module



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


def evaluate_condition(model, sweep, generate_H, routers, radius, samples, mean, std, top_n, seed):
    """One (router count, pairing radius) point, measured against full search."""
    rng = np.random.default_rng(seed + routers)
    routers_xy, devices_xy = sweep.paired_positions(rng, samples, radius, routers)
    H = generate_H.compute_channel_gain(routers_xy, devices_xy, PATHLOSS_EXPONENT, MIN_DISTANCE)
    generate_H.check_channel_gain(H, samples, routers)
    H_flat = H.reshape(samples, -1)

    search = FullSearch(routers, POWER_CANDIDATES, NOISE_POWER)
    optimal = np.empty(samples)
    optimal_power = np.empty((samples, routers))
    for index in range(samples):
        optimal[index], optimal_power[index] = search.best(H[index])

    with torch.no_grad():
        tensor = torch.tensor(H, dtype=torch.float32)
        scores = model(normalize_channel(tensor, mean, std)).numpy()

    ratios, active = {}, {}
    for budget in (1, top_n):
        powers = decode_scores(scores, H_flat, joint_head=False, top_n=budget)
        capacity = compute_sample_capacities(H_flat, powers, routers, NOISE_POWER)
        ratios[budget] = float(np.mean(capacity / optimal))
        active[budget] = float(np.mean((powers > ON_THRESHOLD).sum(axis=1)))

    local = np.array([best_effort(H[i], routers, rng)[0] for i in range(samples)])

    return {
        "k": routers,
        "pairing_radius": "" if radius is None else radius,
        "median_link_sir_db": sweep.median_link_sir_db(H),
        "samples": samples,
        "argmax_ratio": ratios[1],
        "topn_ratio": ratios[top_n],
        "local_search_ratio": float(np.mean(local / optimal)),
        "predicted_active": active[top_n],
        "optimal_active": float(np.mean((optimal_power > ON_THRESHOLD).sum(axis=1))),
    }


def print_report(rows, top_n):
    print()
    print(
        f"{'K':>3} {'반경':>8} {'SIR':>9} {'argmax':>9} {f'top-{top_n}':>9} "
        f"{'국소탐색':>10} {'활성 (예측/최적)':>18}"
    )
    print("-" * 74)
    for row in rows:
        radius = "제약 없음" if row["pairing_radius"] == "" else f"{row['pairing_radius']:g} m"
        print(
            f"{row['k']:>3} {radius:>9} {row['median_link_sir_db']:>+8.1f}dB "
            f"{row['argmax_ratio']:>8.2%} {row['topn_ratio']:>9.2%} "
            f"{row['local_search_ratio']:>9.2%} "
            f"{row['predicted_active']:>8.2f} / {row['optimal_active']:<6.2f}"
        )
    print()
    print("Ratios are against the exact full-search optimum.")
    print("The training condition is the one with no pairing constraint.")


def figure_path(output_dir, stem):
    """Name the figure after its output directory so runs do not overwrite each other."""
    suffix = "" if output_dir.resolve() == RESULTS_DIR.resolve() else f"_{output_dir.name}"
    return FIGURES_DIR / f"{stem}{suffix}.png"


def save_figure(rows, top_n, path):
    """Quality against SIR, one line per router count.

    The training condition sits at the far left of each line, so reading left to
    right is reading further from what the model was trained on.
    """
    use_korean_font()
    colors = {6: "#1d4ed8", 10: "#b45309"}

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    left, right = axes

    for routers in sorted({row["k"] for row in rows}):
        group = sorted((row for row in rows if row["k"] == routers),
                       key=lambda row: row["median_link_sir_db"])
        sir = [row["median_link_sir_db"] for row in group]
        color = colors.get(routers, "#5b6472")
        left.plot(sir, [row["topn_ratio"] * 100 for row in group], "o-",
                  color=color, linewidth=2, label=f"K={routers} · 상위 {top_n}개")
        left.plot(sir, [row["argmax_ratio"] * 100 for row in group], "o--",
                  color=color, alpha=0.45, label=f"K={routers} · argmax")
        # Local search is not trained, so it has no distribution to shift away
        # from. Its flat line is the point of the panel.
        left.plot(sir, [row["local_search_ratio"] * 100 for row in group], ".:",
                  color="#5b6472", alpha=0.8, linewidth=1.4,
                  label="국소 탐색 (학습 없음)" if routers == min(colors) else None)
        right.plot(sir, [row["predicted_active"] for row in group], "o-",
                   color=color, linewidth=2, label=f"K={routers} · 모델")
        right.plot(sir, [row["optimal_active"] for row in group], "s--",
                   color=color, alpha=0.5, label=f"K={routers} · 최적")

    training_sir = min(row["median_link_sir_db"] for row in rows)
    for axis in axes:
        axis.axvline(training_sir, color="#9aa6b4", linestyle=":", linewidth=1.4)
        axis.set_xlabel("링크 SIR 중앙값 (dB)")
        axis.grid(alpha=0.3)

    left.set_ylabel("완전탐색 최적 대비 (%)")
    left.set_title("학습한 간섭 조건을 벗어나면")
    left.legend(fontsize=9, loc="lower left")
    # Above the lines: the lower left corner holds the legend.
    left.text(training_sir + 0.8, left.get_ylim()[1], "학습한 조건",
              fontsize=9.5, color="#5b6472", va="top")

    right.set_ylabel("평균 활성 라우터 수")
    right.set_title("최적이 켜는 수를 따라가는가")
    right.legend(fontsize=9, loc="upper left")

    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path}")


def load_rows(output_dir):
    with (output_dir / "distribution_shift.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for key, value in row.items():
            if key == "pairing_radius":
                row[key] = "" if value == "" else float(value)
            elif key in ("k", "samples"):
                row[key] = int(value)
            else:
                row[key] = float(value)
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RESULTS_DIR / "gnn_model.pt")
    parser.add_argument("--k-values", type=int, nargs="+", default=list(DEFAULT_K_VALUES))
    parser.add_argument("--pairing-radii", type=float, nargs="+", default=None,
                        help="Device-to-router radii in metres; 0 means no constraint.")
    parser.add_argument("--samples", type=int, default=None,
                        help="Per condition. Defaults to 200 at K<=6 and 100 above.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figure-only", action="store_true")
    args = parser.parse_args()
    if args.pairing_radii is None:
        args.pairing_radii = list(DEFAULT_RADII)
    else:
        args.pairing_radii = [None if value <= 0 else value for value in args.pairing_radii]
    return args


def main():
    args = parse_args()
    torch.set_num_threads(4)
    FIGURES_DIR.mkdir(exist_ok=True)

    if args.figure_only:
        save_figure(load_rows(args.output_dir), args.top_n,
                    figure_path(args.output_dir, "distribution_shift"))
        return

    model, mean, std, train_k = load_model(args.checkpoint)
    sweep = load_module("16_interference_sweep.py", "interference_sweep")
    generate_H = load_module("01_generate_H.py", "generate_H")
    print(f"checkpoint trained on K = {train_k}, uniform placement only")

    rows = []
    for routers in sorted(args.k_values):
        samples = args.samples or DEFAULT_SAMPLES.get(routers, 100)
        for radius in args.pairing_radii:
            started = time.perf_counter()
            row = evaluate_condition(
                model, sweep, generate_H, routers, radius, samples,
                mean, std, args.top_n, args.seed,
            )
            rows.append(row)
            label = "uniform" if radius is None else f"r={radius:g}"
            print(
                f"  K={routers:>2} {label:>9}  SIR {row['median_link_sir_db']:+.1f}dB  "
                f"top-{args.top_n} {row['topn_ratio']:.2%}  "
                f"({time.perf_counter() - started:.0f}s)",
                flush=True,
            )

    print_report(rows, args.top_n)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "distribution_shift.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {path}")
    save_figure(rows, args.top_n, figure_path(args.output_dir, "distribution_shift"))

    write_metadata(
        args.output_dir / "distribution_shift_metadata.json",
        "distribution_shift",
        {
            "train_k": train_k,
            "trained_on": "uniform placement, median link SIR about -12.3 dB",
            "k_values": sorted(args.k_values),
            "pairing_radii": [r if r is not None else "none" for r in args.pairing_radii],
            "top_n": args.top_n,
            "reference": "exact full search",
        },
    )


if __name__ == "__main__":
    main()
