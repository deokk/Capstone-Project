"""비지도 DNN의 반올림 손실을 디코딩 단계에서 얼마나 되찾을 수 있는가.

9.13절에서 비지도 DNN은 간섭이 약한 지점(+17.1 dB)에서 soft 성능 98%인데
argmax로 반올림하면 79%로 무너졌다. 모델이 아니라 "연속 완화값 -> 이산 후보"
단계의 문제이므로, 재학습 없이 디코딩만 바꿔 보는 것이 먼저다.

비교하는 디코딩 (모두 채널 H만 쓰고 라벨은 쓰지 않는다):
- argmax: 라우터마다 확률이 가장 큰 후보. 학습 스크립트의 기본값.
- 기댓값 반올림: 라우터마다 soft 전력(확률 가중 평균)에 가장 가까운 후보.
  분포가 퍼져 있어 최빈값은 OFF인데 기댓값은 0.3인 경우를 바로잡는다.
- 상위 N개: 로짓 합으로 순위를 매긴 완전한 전력 벡터 N개를 실제 합용량으로 재채점.
- 표본 N개: softmax 분포에서 벡터 N개를 뽑아 argmax·기댓값 반올림과 함께 재채점.
  순위가 아니라 분포 자체를 쓰므로 퍼진 분포에서 다른 후보가 나온다.
- 기댓값 반올림 + 상위 N개: 위 둘의 합집합을 재채점. 비용은 N+1 회 용량 계산.

soft(연속 전력) 성능은 이산 후보로는 낼 수 없는 값이므로 상한 참고용으로만 적는다.

입력은 `16_interference_sweep.py`가 남긴 지점별 체크포인트다. seed 폴더가 여럿
있으면 전부 읽어 평균과 표준편차를 낸다.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from communication import compute_sample_capacities
from decoding import DEFAULT_TOP_N, candidate_vectors, load_scores
from experiment_config import K, NOISE_POWER, POWER_CANDIDATES, RANDOM_SEED, RESULTS_DIR

SWEEP_ROOT = Path("sweep_runs") / "interference"
POINTS = (("uniform", "제약 없음"), ("r25", "25 m"), ("r15", "15 m"), ("r8", "8 m"))
CHECKPOINT = "unsupervised_model.pt"


def softmax(scores):
    shifted = scores - scores.max(axis=2, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=2, keepdims=True)


def nearest_candidate(power):
    """연속 전력을 가장 가까운 이산 후보로. [samples, K] -> [samples, K]."""
    distance = np.abs(power[..., None] - POWER_CANDIDATES[None, None, :])
    return POWER_CANDIDATES[distance.argmin(axis=2)]


def sample_vectors(probabilities, count, rng):
    """softmax 분포에서 라우터별로 독립 표본을 뽑아 완전한 벡터 count개를 만든다."""
    samples, routers, candidates = probabilities.shape
    cumulative = probabilities.cumsum(axis=2)
    draws = rng.uniform(size=(samples, count, routers, 1))
    indices = (draws > cumulative[:, None, :, :]).sum(axis=3)
    return POWER_CANDIDATES[np.minimum(indices, candidates - 1)]


def best_of(candidates, H_flat):
    """후보 [samples, n, K] 중 실제 합용량이 가장 큰 벡터의 용량. [samples]."""
    samples, count, routers = candidates.shape
    flat = candidates.reshape(-1, routers)
    repeated = np.repeat(H_flat, count, axis=0)
    capacity = compute_sample_capacities(repeated, flat, routers, NOISE_POWER)
    return capacity.reshape(samples, count).max(axis=1)


def evaluate_point(checkpoint, data_dir, top_n, rng):
    H_flat = np.loadtxt(data_dir / "H_test.dat")
    optimal = np.loadtxt(data_dir / "label_test.dat")[:, 0]
    scores = load_scores(checkpoint, H_flat, joint_head=False)
    probabilities = softmax(scores)

    soft_power = probabilities @ POWER_CANDIDATES
    argmax_power = POWER_CANDIDATES[scores.argmax(axis=2)]
    rounded_power = nearest_candidate(soft_power)
    ranked = candidate_vectors(scores, joint_head=False, max_n=top_n)
    sampled = sample_vectors(probabilities, top_n, rng)

    def ratio(power_or_candidates):
        if power_or_candidates.ndim == 2:
            capacity = compute_sample_capacities(H_flat, power_or_candidates, K, NOISE_POWER)
        else:
            capacity = best_of(power_or_candidates, H_flat)
        return float(np.mean(capacity / optimal))

    stack = lambda *parts: np.concatenate([p if p.ndim == 3 else p[:, None, :] for p in parts], axis=1)
    disagreement = float(np.mean((argmax_power != rounded_power).any(axis=1)))
    return {
        "soft (상한)": ratio(soft_power),
        "argmax": ratio(argmax_power),
        "기댓값 반올림": ratio(rounded_power),
        f"상위 {top_n}개": ratio(ranked),
        f"표본 {top_n}개": ratio(stack(argmax_power, rounded_power, sampled)),
        f"기댓값 반올림 + 상위 {top_n}개": ratio(stack(rounded_power, ranked)),
    }, disagreement


def result_dirs(point_dir):
    """seed 42는 `results/`, 나머지는 `results_seed<seed>/`에 있다."""
    found = []
    if (point_dir / "results" / CHECKPOINT).exists():
        found.append((RANDOM_SEED, point_dir / "results"))
    for directory in sorted(point_dir.glob("results_seed*")):
        if (directory / CHECKPOINT).exists():
            found.append((int(directory.name.replace("results_seed", "")), directory))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-root", type=Path, default=SWEEP_ROOT)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "unsupervised_rounding.csv")
    args = parser.parse_args()

    rows = []
    for folder, label in POINTS:
        point_dir = args.sweep_root / folder
        runs = result_dirs(point_dir)
        if not runs:
            print(f"{label}: 체크포인트 없음, 건너뜀")
            continue
        metadata = json.loads((point_dir / "data" / "channel_metadata.json").read_text(encoding="utf-8"))
        sir_db = metadata["details"]["median_link_sir_db"]
        per_seed = {}
        disagreements = []
        for seed, directory in runs:
            rng = np.random.default_rng(seed)
            ratios, disagreement = evaluate_point(directory / CHECKPOINT, point_dir / "data", args.top_n, rng)
            disagreements.append(disagreement)
            for name, value in ratios.items():
                per_seed.setdefault(name, []).append(value)

        print(f"\n=== {label} (링크 SIR {sir_db:+.1f} dB, seed {len(runs)}개) ===")
        print(f"  argmax와 기댓값 반올림이 다른 샘플: {statistics.mean(disagreements):.1%}")
        for name, values in per_seed.items():
            mean = statistics.mean(values)
            std = statistics.stdev(values) if len(values) > 1 else 0.0
            print(f"  {name:<24} {mean:8.2%} ± {std:.2%}")
            rows.append({
                "pairing_radius": label, "median_link_sir_db": sir_db, "decoding": name,
                "mean_ratio": mean, "std_ratio": std, "seeds": len(values),
                "argmax_vs_rounded_disagreement": statistics.mean(disagreements),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
