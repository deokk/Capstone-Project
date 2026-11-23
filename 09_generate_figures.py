"""Generate presentation figures from the validated current experiment."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "capstone-matplotlib-cache")
)

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from artifact_metadata import require_compatible_metadata, write_metadata
from figure_style import use_korean_font
from experiment_config import (
    AREA_SIZE,
    DATA_DIR,
    EPSILON,
    FIGURES_DIR,
    K,
    RESULTS_DIR,
)


SAMPLE_INDEX = 0
NUM_INTERFERENCE_LINKS = 8
ON_THRESHOLD = 1e-5


def save_figure(filename):
    path = FIGURES_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def parse_positions(row):
    routers = row[: 2 * K].reshape(K, 2)
    devices = row[2 * K :].reshape(K, 2)
    return routers, devices


def draw_network(routers, devices, title, filename, interference_edges=None):
    plt.figure(figsize=(8, 6))
    for k in range(K):
        plt.plot(
            [routers[k, 0], devices[k, 0]],
            [routers[k, 1], devices[k, 1]],
            color="black",
            linewidth=1.6,
            label="Desired link" if k == 0 else None,
        )
    if interference_edges:
        for edge_index, (device_index, router_index) in enumerate(interference_edges):
            plt.plot(
                [routers[router_index, 0], devices[device_index, 0]],
                [routers[router_index, 1], devices[device_index, 1]],
                color="gray",
                linestyle="--",
                linewidth=1.1,
                label="Strong interference" if edge_index == 0 else None,
            )

    plt.scatter(routers[:, 0], routers[:, 1], marker="^", s=90, color="red", label="Router")
    plt.scatter(devices[:, 0], devices[:, 1], marker="o", s=65, color="blue", label="IoT device")
    for k in range(K):
        plt.text(routers[k, 0] + 1.2, routers[k, 1] + 1.2, f"R{k + 1}")
        plt.text(devices[k, 0] + 1.2, devices[k, 1] + 1.2, f"D{k + 1}")

    plt.xlim(0, AREA_SIZE)
    plt.ylim(0, AREA_SIZE)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(alpha=0.3)
    plt.xlabel("x position (m)")
    plt.ylabel("y position (m)")
    plt.title(title)
    plt.legend(loc="best")
    save_figure(filename)


def strongest_interference_edges(H):
    edges = [
        (H[k, m], k, m)
        for k in range(K)
        for m in range(K)
        if m != k
    ]
    edges.sort(reverse=True)
    return [(k, m) for _, k, m in edges[:NUM_INTERFERENCE_LINKS]]


def generate_layout_figures(positions_train, positions_test, H_test):
    train_routers, train_devices = parse_positions(positions_train[SAMPLE_INDEX])
    test_routers, test_devices = parse_positions(positions_test[SAMPLE_INDEX])
    H_sample = H_test[SAMPLE_INDEX].reshape(K, K)

    draw_network(
        train_routers,
        train_devices,
        "Training Sample Network Layout",
        "network_train_sample.png",
    )
    draw_network(
        test_routers,
        test_devices,
        "Test Sample Network Layout",
        "network_test_sample.png",
    )
    draw_network(
        test_routers,
        test_devices,
        "Desired Links and Strong Interference Links",
        "test_interference_graph.png",
        strongest_interference_edges(H_sample),
    )

    plt.figure(figsize=(7, 6))
    image = plt.imshow(np.log10(H_sample + EPSILON), cmap="turbo")
    plt.colorbar(image, label="log10 channel power gain")
    plt.scatter(np.arange(K), np.arange(K), marker="s", s=120, facecolors="none", edgecolors="white", linewidths=2)
    plt.xticks(np.arange(K), np.arange(1, K + 1))
    plt.yticks(np.arange(K), np.arange(1, K + 1))
    plt.xlabel("Router index m")
    plt.ylabel("Device index k")
    plt.title("Channel Gain Matrix H")
    save_figure("test_channel_heatmap.png")


def grouped_bar_offsets(count, width):
    """Centre `count` bars of the given width on each tick."""
    return [(index - (count - 1) / 2) * width for index in range(count)]


def generate_method_figures(
    label_test, dnn_result, unsup_result, dqn_result, branching_result, branching_diff_result, ratios
):
    power_methods = {
        "Full-search": label_test[:, 1 : 1 + K],
        "Supervised DNN": dnn_result[:, 4 : 4 + K],
        "Unsupervised DNN hard": unsup_result[:, 12 : 12 + K],
        "DQN": dqn_result[:, 5 : 5 + K],
        "Branching global": branching_result[:, 4 : 4 + K],
        "Branching difference": branching_diff_result[:, 4 : 4 + K],
    }

    sample_powers = np.column_stack(
        [powers[SAMPLE_INDEX] for powers in power_methods.values()]
    )
    x = np.arange(1, K + 1)
    width = 0.14
    offsets = grouped_bar_offsets(len(power_methods), width)
    plt.figure(figsize=(10, 5.5))
    for index, name in enumerate(power_methods):
        plt.bar(x + offsets[index], sample_powers[:, index], width, label=name)
    plt.xticks(x)
    plt.ylim(0, 1.08)
    plt.grid(axis="y", alpha=0.3)
    plt.xlabel("Router index")
    plt.ylabel("Transmit power")
    plt.title("Power Allocation for One Test Sample")
    plt.legend(loc="best", fontsize=9)
    save_figure("power_allocation_sample.png")

    # Columns 8 and 9 hold the branching variants; 06 appends them after the
    # original eight so the positions above stay valid.
    ratio_names = ["Full", "DNN", "Unsup", "DQN", "Branch", "Branch-diff", "Random", "All-max"]
    ratio_columns = [1, 2, 4, 5, 8, 9, 6, 7]
    avg_ratios = [ratios[:, column].mean() for column in ratio_columns]
    plt.figure(figsize=(9, 5.5))
    plt.bar(ratio_names, avg_ratios, color="#2563eb")
    plt.ylim(0, 1.1)
    plt.grid(axis="y", alpha=0.3)
    plt.ylabel("Average capacity ratio")
    plt.title("Average Capacity Ratio")
    save_figure("average_capacity_ratio.png")

    plt.figure(figsize=(9, 5.5))
    plt.boxplot(
        [ratios[:, column] for column in [2, 4, 5, 8, 9, 6, 7]],
        tick_labels=["DNN", "Unsup", "DQN", "Branch", "Branch-diff", "Random", "All-max"],
    )
    plt.grid(axis="y", alpha=0.3)
    plt.ylabel("Capacity ratio")
    plt.title("Capacity Ratio Distribution")
    save_figure("capacity_ratio_boxplot.png")

    plt.figure(figsize=(10, 5.5))
    for index, (name, powers) in enumerate(power_methods.items()):
        on_ratio = np.mean(powers > ON_THRESHOLD, axis=0)
        plt.bar(x + offsets[index], on_ratio, width, label=name)
    plt.xticks(x)
    plt.ylim(0, 1.05)
    plt.grid(axis="y", alpha=0.3)
    plt.xlabel("Router index")
    plt.ylabel("ON ratio")
    plt.title("Router Activation Ratio")
    plt.legend(loc="best", fontsize=9)
    save_figure("router_on_ratio.png")

    actions, counts = np.unique(dqn_result[:, 4].astype(int), return_counts=True)
    order = np.argsort(counts)[::-1][:10]
    top_actions = actions[order]
    top_counts = counts[order]
    plt.figure(figsize=(9, 5.5))
    plt.bar([str(value) for value in top_actions], top_counts, color="#2563eb")
    plt.grid(axis="y", alpha=0.3)
    plt.xlabel("Action index")
    plt.ylabel("Selection count")
    plt.title("Top DQN Actions")
    save_figure("dqn_action_distribution.png")



TOP_N_VALUES = (1, 2, 5, 10, 20)

DECODING_ROWS = [
    ("supervised_dnn", "-", "Supervised DNN", "#1d4ed8", False),
    ("unsupervised_dnn", "-", "Unsupervised DNN", "#7c9fd4", False),
    ("joint_dqn", "50k", "Joint DQN (결합, 5^K)", "#b45309", True),
    ("branching_global", "200k", "Branching global (분해, K×5)", "#2f6b4f", False),
    ("branching_diff", "200k", "Branching diff (분해, K×5)", "#79b89a", False),
]

# Every measured configuration, for the seed-stability figure.
STABILITY_ROWS = [
    ("supervised_dnn", "-", "Supervised DNN", False),
    ("unsupervised_dnn", "-", "Unsupervised DNN", False),
    ("joint_dqn", "50k", "Joint DQN 50k (대조군)", True),
    ("branching_global", "50k", "Branching global 50k", False),
    ("branching_diff", "50k", "Branching diff 50k", False),
    ("branching_global", "200k", "Branching global 200k", False),
    ("branching_diff", "200k", "Branching diff 200k", False),
]

ARGMAX_COLOR = "#c3cfe0"
TOPN_COLOR = "#1d4ed8"
CONTROL_COLOR = "#b45309"


def load_decoding_results():
    """Read the top-N decoding summary.

    Returns {(method, episodes): {"mean": {top_n: ratio}, "std": {top_n: ratio}}}.
    The standard deviation is across the three training seeds.
    """
    path = RESULTS_DIR / "topn_decoding_3seed.csv"
    with path.open(encoding="utf-8") as f:
        header = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f if line.strip()]

    table = {}
    for row in rows:
        record = dict(zip(header, row))
        key = (record["method"], record["episodes"])
        table[key] = {
            statistic: {n: float(record[f"top{n}_{statistic}"]) for n in TOP_N_VALUES}
            for statistic in ("mean", "std")
        }
    return table


def generate_seed_stability_figure(table):
    """
    Show how much each method moves between training seeds, under both decodings.

    Left: mean ratio to the full-search optimum with a +/- one standard deviation
    bar across the three seeds.
    Right: that standard deviation on its own, on a log axis. Top-N decoding does
    not only raise the mean, it also shrinks the spread - except for the joint
    DQN, which already selects whole vectors and therefore has no decoding loss
    to remove. That control is what ties the shrinking spread to the decoding.
    """
    labels = [label for _, _, label, _ in STABILITY_ROWS]
    keys = [(method, episodes) for method, episodes, _, _ in STABILITY_ROWS]
    is_control = [control for _, _, _, control in STABILITY_ROWS]

    argmax_mean = [table[key]["mean"][1] * 100 for key in keys]
    argmax_std = [table[key]["std"][1] * 100 for key in keys]
    topn_mean = [table[key]["mean"][10] * 100 for key in keys]
    topn_std = [table[key]["std"][10] * 100 for key in keys]

    y = np.arange(len(labels))
    figure, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.55, 1]})
    left, right = axes

    # Dots rather than bars: the x axis is cut off well above zero, which would
    # make bar lengths exaggerate the differences between methods.
    for index in range(len(labels)):
        left.plot([argmax_mean[index], topn_mean[index]], [y[index], y[index]],
                  color="#9aa6b4", linewidth=1.2, zorder=1)
    left.errorbar(argmax_mean, y, xerr=argmax_std, fmt="o", markersize=9,
                  color=ARGMAX_COLOR, markeredgecolor="#5b6472", ecolor="#5b6472",
                  capsize=4, linestyle="none", label="독립 argmax", zorder=2)
    left.errorbar(topn_mean, y, xerr=topn_std, fmt="o", markersize=9,
                  color=TOPN_COLOR, ecolor=TOPN_COLOR, capsize=4, linestyle="none",
                  label="상위 10개 디코딩", zorder=3)
    for index in range(len(labels)):
        left.text(topn_mean[index] + topn_std[index] + 1.0, y[index],
                  f"{topn_mean[index]:.2f}%", va="center", fontsize=9.5,
                  color=TOPN_COLOR, fontweight="bold")
    left.set_yticks(y)
    left.set_yticklabels(labels, fontsize=10)
    left.set_ylim(len(labels) - 0.5, -0.7)
    left.set_xlim(58, 106)
    left.set_xlabel("완전탐색 대비 평균 성능 (%)  ·  가로선은 3-seed 표준편차")
    left.set_title("3-seed 평균과 seed 변동")
    left.grid(axis="x", alpha=0.3)

    right.plot(argmax_std, y, "o", markersize=9, color=ARGMAX_COLOR,
               markeredgecolor="#5b6472", linestyle="none", label="독립 argmax")
    right.plot(topn_std, y, "o", markersize=9, color=TOPN_COLOR,
               linestyle="none", label="상위 10개 디코딩")
    # Always draw argmax -> top-N, so a method whose spread grew points the other
    # way. Branching diff 50k is the one case where it does.
    for index, control in enumerate(is_control):
        grew = topn_std[index] > argmax_std[index]
        arrow_color = CONTROL_COLOR if control else ("#b4521f" if grew else "#9aa6b4")
        right.annotate("", xy=(topn_std[index], y[index]), xytext=(argmax_std[index], y[index]),
                       arrowprops={"arrowstyle": "->", "color": arrow_color, "linewidth": 1.4})
        if control:
            right.text(max(argmax_std[index], topn_std[index]) * 1.3, y[index] - 0.32,
                       "대조군: 거의 줄지 않음", va="center", fontsize=9.5, color=CONTROL_COLOR)
        elif grew:
            right.text(topn_std[index] * 1.35, y[index] - 0.32, "오히려 늘어남",
                       va="center", fontsize=9.5, color="#b4521f")

    right.set_yticks(y)
    right.set_yticklabels([])
    right.set_ylim(len(labels) - 0.5, -0.7)
    right.set_xscale("log")
    right.set_xlim(0.003, 6.0)
    # Explicit labels: the Korean font has no superscript-minus glyph, so the
    # default log formatter would render 10^-2 as a missing character.
    ticks = [0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
    right.set_xticks(ticks)
    right.set_xticklabels([f"{value:g}" for value in ticks], fontsize=9.5)
    right.minorticks_off()
    right.set_xlabel("3-seed 표준편차 (%p, 로그 축)")
    right.set_title("디코딩을 고치면 seed 변동도 줄어든다")
    right.grid(axis="x", alpha=0.3)

    # One legend under both panels, so it cannot cover the per-row value labels.
    handles, legend_labels = left.get_legend_handles_labels()
    figure.legend(handles, legend_labels, loc="lower center", ncol=2, fontsize=10, frameon=False)

    figure.tight_layout(rect=(0, 0.06, 1, 1))
    path = FIGURES_DIR / "seed_stability.png"
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {path}")


def generate_decoding_figure(table):
    """
    Show that independent argmax, not model capacity, caused the reported gap.

    Left: the two decodings side by side. The joint DQN scores complete power
    vectors already, so its line stays flat while the factored models climb past
    it - the crossing is the point.
    Right: the same numbers as a recovery size, with the joint DQN as control.
    """
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})
    left, right = axes

    for (method, episodes, label, color, is_control) in DECODING_ROWS:
        values = table[(method, episodes)]["mean"]
        start, end = values[1] * 100, values[10] * 100
        width = 3.4 if is_control else 2.0
        left.plot([0, 1], [start, end], marker="o", markersize=8, linewidth=width,
                  color=color, zorder=3)
        left.annotate(f"{label}   {start:.2f}%", (0, start), textcoords="offset points",
                      xytext=(-12, 0), ha="right", va="center", fontsize=10.5, color=color)
        left.annotate(f"{end:.2f}%", (1, end), textcoords="offset points",
                      xytext=(12, 0), ha="left", va="center", fontsize=10.5,
                      color=color, fontweight="bold" if is_control else "normal")

    lows = [table[(row[0], row[1])]["mean"][1] * 100 for row in DECODING_ROWS]
    highs = [table[(row[0], row[1])]["mean"][10] * 100 for row in DECODING_ROWS]
    span = max(highs) - min(lows)
    left.set_ylim(min(lows) - span * 0.12, max(highs) + span * 0.10)
    left.set_xlim(-1.55, 1.45)
    left.set_xticks([0, 1])
    left.set_xticklabels(["argmax\n(라우터별 독립 선택)", "상위 10개\n실제 용량으로 재평가"], fontsize=11)
    left.set_ylabel("최적 대비 성능 (%)", fontsize=11)
    left.set_title("같은 모델, 디코딩만 교체", fontsize=13, pad=12)
    left.grid(axis="y", alpha=0.25)

    labels = [row[2] for row in DECODING_ROWS]
    recovery = [
        (table[(row[0], row[1])]["mean"][10] - table[(row[0], row[1])]["mean"][1]) * 100
        for row in DECODING_ROWS
    ]
    colors = [row[3] for row in DECODING_ROWS]

    bars = right.barh(range(len(labels)), recovery, color=colors, height=0.6)
    for index, (bar, value) in enumerate(zip(bars, recovery)):
        right.text(value + 0.25, index, f"+{value:.2f}%p", va="center", fontsize=10.5,
                   fontweight="bold" if DECODING_ROWS[index][4] else "normal")

    right.set_yticks(range(len(labels)))
    right.set_yticklabels(labels, fontsize=10)
    right.invert_yaxis()
    right.set_xlabel("디코딩 교체로 회복한 성능 (%p)", fontsize=11)
    right.set_title("결합형만 회복폭이 작다 = 원인은 독립 선택", fontsize=13, pad=12)
    right.set_xlim(0, max(recovery) * 1.28)
    right.grid(axis="x", alpha=0.25)

    save_figure("decoding_comparison.png")


def main():
    require_compatible_metadata(DATA_DIR / "channel_metadata.json", "channel_data")
    require_compatible_metadata(DATA_DIR / "label_metadata.json", "fullsearch_labels")
    require_compatible_metadata(RESULTS_DIR / "comparison_metadata.json", "method_comparison")
    FIGURES_DIR.mkdir(exist_ok=True)

    positions_train = np.loadtxt(DATA_DIR / "positions_train.dat")
    positions_test = np.loadtxt(DATA_DIR / "positions_test.dat")
    H_test = np.loadtxt(DATA_DIR / "H_test.dat")
    label_test = np.loadtxt(DATA_DIR / "label_test.dat")
    dnn_result = np.loadtxt(RESULTS_DIR / "dnn_result.dat")
    unsup_result = np.loadtxt(RESULTS_DIR / "unsupervised_result.dat")
    dqn_result = np.loadtxt(RESULTS_DIR / "dqn_result.dat")
    branching_result = np.loadtxt(RESULTS_DIR / "branching_dqn_result.dat")
    branching_diff_result = np.loadtxt(RESULTS_DIR / "branching_dqn_diff_result.dat")
    ratios = np.loadtxt(RESULTS_DIR / "method_capacity_ratios.dat")

    generate_layout_figures(positions_train, positions_test, H_test)
    generate_method_figures(
        label_test,
        dnn_result,
        unsup_result,
        dqn_result,
        branching_result,
        branching_diff_result,
        ratios,
    )

    decoding_path = RESULTS_DIR / "topn_decoding_3seed.csv"
    if decoding_path.exists():
        use_korean_font()
        decoding_table = load_decoding_results()
        generate_decoding_figure(decoding_table)
        generate_seed_stability_figure(decoding_table)
    else:
        print(f"Skipping decoding and seed-stability figures; run 13_topn_decoding.py first.")

    write_metadata(FIGURES_DIR / "figure_metadata.json", "figures")


if __name__ == "__main__":
    main()
