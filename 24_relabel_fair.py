"""기존 채널 데이터에 비례공정 최적 전력벡터를 라벨로 붙인다.

`17_generate_variable_k.py`가 만든 라벨은 합용량 최적해다. 같은 채널에 대해
비례공정 최적해를 전수 탐색으로 다시 구해 `label_fair_<split>.dat`로 저장한다.
채널은 건드리지 않으므로 두 운영점은 **같은 데이터 위에서** 비교된다.

탐색 공간은 4^K다. 비례공정은 꺼진 링크에 log(0) = -inf 를 주므로 전력 0을
포함한 벡터가 전부 탈락하고, 따라서 0을 빼고 세어도 정확하다(근사가 아니다).

저장 형식은 기존 라벨과 같은 [값, 전력...] K+1열이다. 0열에는 비례공정 값이
아니라 **그 해의 합용량**을 넣는다. 로그 합은 음수라 비율 지표로 쓸 수 없고,
합용량을 넣어 두면 "이 운영점이 합용량을 얼마나 내주는지"를 바로 읽을 수 있다.
비례공정 값 자체는 전력과 H로 언제든 다시 계산된다.
"""

import argparse
import itertools
import time
from pathlib import Path

import numpy as np

from experiment_config import NOISE_POWER
from fairness import FAIR, candidate_powers, label_filename, link_capacities, \
    score_from_link_capacities


# 한 번에 평가할 전력벡터 수. 캐시에 들어갈 만큼만 잘라서 돈다.
DEFAULT_CHUNK = 8192


def action_table(objective, routers):
    return np.array(list(itertools.product(candidate_powers(objective), repeat=routers)))


def best_vectors(H_rows, routers, objective, chunk):
    """샘플마다 목적함수를 최대화하는 전력벡터와 그 합용량."""
    actions = action_table(objective, routers)
    H_all = np.asarray(H_rows).reshape(-1, routers, routers)
    powers = np.zeros((len(H_all), routers))
    capacities = np.zeros(len(H_all))

    for index, H in enumerate(H_all):
        best_score, best_action = -np.inf, None
        for start in range(0, len(actions), chunk):
            block = actions[start:start + chunk]
            caps = link_capacities(H, block, NOISE_POWER)
            scores = score_from_link_capacities(objective, caps)
            position = int(scores.argmax())
            if scores[position] > best_score:
                best_score = float(scores[position])
                best_action = block[position]
                best_capacity = float(caps[position].sum())
        powers[index] = best_action
        capacities[index] = best_capacity
    return capacities, powers


def relabel(data_root, routers, split, objective, chunk, overwrite):
    directory = data_root / f"k{routers:02d}"
    source = directory / f"H_{split}.dat"
    if not source.exists():
        print(f"K = {routers:2d} {split:5s}: {source} 없음, 건너뜀")
        return None

    target = directory / label_filename(objective, split)
    if target.exists() and not overwrite:
        print(f"K = {routers:2d} {split:5s}: {target.name} 이미 있음, 건너뜀")
        return None

    H_rows = np.loadtxt(source)
    started = time.perf_counter()
    capacities, powers = best_vectors(H_rows, routers, objective, chunk)
    elapsed = time.perf_counter() - started

    labels = np.column_stack([capacities, powers])
    np.savetxt(target, labels)
    active = (powers > 0).sum(axis=1).mean()
    print(f"K = {routers:2d} {split:5s}: {len(H_rows):5d}샘플, "
          f"{len(candidate_powers(objective)) ** routers:,}가지 탐색, "
          f"평균 켜짐 {active:.2f}/{routers}, 합용량 {capacities.mean():.3f}, "
          f"{elapsed:.1f}초 -> {target.name}")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data_mixed"))
    parser.add_argument("--k-values", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--objective", default=FAIR, help="지금은 fair만 의미가 있다")
    parser.add_argument("--chunk", type=int, default=DEFAULT_CHUNK)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    total = 0.0
    for routers in args.k_values:
        for split in args.splits:
            elapsed = relabel(args.data_root, routers, split, args.objective,
                              args.chunk, args.overwrite)
            total += elapsed or 0.0
    print(f"\n합계 {total:.1f}초")


if __name__ == "__main__":
    main()
