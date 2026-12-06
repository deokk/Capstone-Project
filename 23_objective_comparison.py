"""목적함수를 바꾸면 켜지는 라우터 수가 어떻게 달라지는지 측정한다.

"합용량 최대화 때문에 라우터가 너무 많이 꺼지는 것 아닌가"라는 질문에 답하기
위한 실험이다. 모델을 쓰지 않고 각 목적함수의 최적해를 완전탐색으로 직접 구하므로,
여기서 보이는 차이는 전부 목적함수 탓이고 학습 품질과는 무관하다.

세 가지 목적함수를 비교한다.

- 합용량      sum_k C_k                   현재 프로젝트가 쓰는 목적
- 비례공정    sum_k log(C_k)              C_k = 0 이면 -inf 라 아무도 못 끈다
- 최소 M개 ON 합용량 최대, 단 ON >= M     꺼짐 수에만 상한을 두는 절충안

세 가지 배치 조건에서 각각 잰다. 조건을 같이 바꾸는 이유는, 꺼짐이 목적함수 탓인지
배치 탓인지가 이 실험의 핵심 질문이기 때문이다.
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from experiment_config import (
    AREA_SIZE,
    K,
    MIN_DISTANCE,
    NOISE_POWER,
    PATHLOSS_EXPONENT,
    POWER_CANDIDATES,
    RANDOM_SEED,
    RESULTS_DIR,
)


# 링크가 "쓸만하다"고 보는 기준. 켜져 있다는 것과 서비스된다는 것은 다르므로,
# ON 개수만으로는 현실성을 판단할 수 없어 이 기준을 따로 센다.
USEFUL_BITS = 1.0


def generate_channels(rng, sample_count, pairing_radius):
    """라우터는 전 영역에 고르게, 기기는 조건에 따라 배치한 뒤 H를 만든다.

    pairing_radius가 None이면 기기도 전 영역에 독립적으로 뿌린다(현재 학습 조건).
    값이 있으면 기기를 자기 라우터 반경 안으로 당긴다. 실제 IoT 배치에 가깝고,
    링크 SIR이 크게 올라간다.
    """
    routers = rng.uniform(0.0, AREA_SIZE, size=(sample_count, K, 2))
    if pairing_radius is None:
        devices = rng.uniform(0.0, AREA_SIZE, size=(sample_count, K, 2))
    else:
        angle = rng.uniform(0.0, 2.0 * np.pi, size=(sample_count, K))
        # sqrt로 원판 넓이에 대해 고르게 뽑는다. 안 하면 중심에 몰린다.
        radius = pairing_radius * np.sqrt(rng.uniform(0.0, 1.0, size=(sample_count, K)))
        offset = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
        devices = np.clip(routers + offset, 0.0, AREA_SIZE)

    displacement = devices[:, :, np.newaxis, :] - routers[:, np.newaxis, :, :]
    distances = np.maximum(np.linalg.norm(displacement, axis=-1), MIN_DISTANCE)
    return 1.0 / distances ** PATHLOSS_EXPONENT


def link_capacities(H, power_vectors):
    """전력벡터마다 라우터별 용량.

    C_k = log2(1 + P_k H[k,k] / (N + sum_{m!=k} P_m H[k,m])).
    H는 이미 전력 이득이므로 제곱하지 않는다.
    """
    desired = power_vectors * np.diag(H)[np.newaxis, :]
    interference = power_vectors.dot(H.T) - desired
    return np.log2(1.0 + np.maximum(desired / (NOISE_POWER + interference), 0.0))


def evaluate_condition(rng, sample_count, pairing_radius, minimum_active):
    """한 배치 조건에서 목적함수별 최적해를 모두 구해 평균을 낸다."""
    actions = np.array(list(itertools.product(POWER_CANDIDATES, repeat=K)))
    active_count = (actions > 0).sum(axis=1)
    minimum_sets = {m: np.where(active_count >= m)[0] for m in minimum_active}

    names = ["합용량", "비례공정"] + [f"최소 {m}개 ON" for m in minimum_active]
    records = {name: [] for name in names}

    for H in generate_channels(rng, sample_count, pairing_radius):
        capacities = link_capacities(H, actions)
        totals = capacities.sum(axis=1)
        best_total = totals.max()

        def add(name, index):
            row = capacities[index]
            records[name].append((
                totals[index] / best_total,            # 합용량 최대 대비
                active_count[index],
                row.min(),
                (row >= USEFUL_BITS).sum(),
            ))

        add("합용량", int(totals.argmax()))

        # 비례공정은 꺼진 링크에 log(0) = -inf 를 주므로 전부 켠 해만 남는다.
        with np.errstate(divide="ignore"):
            fairness = np.where(capacities > 0, np.log(capacities), -np.inf).sum(axis=1)
        add("비례공정", int(fairness.argmax()))

        for m, allowed in minimum_sets.items():
            add(f"최소 {m}개 ON", int(allowed[totals[allowed].argmax()]))

    return {name: np.array(values) for name, values in records.items()}


def condition_label(pairing_radius):
    return "제약 없음" if pairing_radius is None else f"반경 {pairing_radius:.0f}m"


def print_table(label, results):
    print(f"\n[{label}]")
    print(f"{'목적함수':<14}{'켜짐':>7}{'합용량 비':>11}{'최약 링크':>11}{'쓸만한 링크':>12}")
    for name, values in results.items():
        print(f"{name:<14}{values[:, 1].mean():>7.2f}{values[:, 0].mean() * 100:>10.1f}%"
              f"{values[:, 2].mean():>11.3f}{values[:, 3].mean():>12.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--pairing-radii", type=float, nargs="*", default=[15.0, 8.0],
                        help="근접 페어링 반경. 제약 없는 조건은 항상 포함된다.")
    parser.add_argument("--minimum-active", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--output", type=Path,
                        default=RESULTS_DIR / "objective_comparison.csv")
    args = parser.parse_args()

    print(f"K={K}, 조건당 {args.samples}샘플, 샘플마다 "
          f"{len(POWER_CANDIDATES) ** K:,}가지 전수 탐색")
    print(f"'쓸만한 링크' = {USEFUL_BITS} bit/s/Hz 이상 받는 링크 수 ({K}개 중)")

    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for pairing_radius in [None] + list(args.pairing_radii):
        results = evaluate_condition(rng, args.samples, pairing_radius, args.minimum_active)
        label = condition_label(pairing_radius)
        print_table(label, results)
        for name, values in results.items():
            rows.append({
                "condition": label,
                "objective": name,
                "active_mean": values[:, 1].mean(),
                "capacity_ratio_mean": values[:, 0].mean(),
                "weakest_link_bits_mean": values[:, 2].mean(),
                "useful_links_mean": values[:, 3].mean(),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
