"""라우터 배치 패턴이 바뀌어도 모델이 버티는가.

9.17·9.18절에서 바꾼 조건은 **기기**를 자기 라우터 쪽으로 당기는 것뿐이었다.
라우터 자체는 늘 전 영역에 고르게 뿌렸으므로, 모델이 본 기하 구조는 사실상
한 종류였다. 실제 설치는 몰려 있거나 줄지어 있거나 격자이거나 한쪽 구석이다.
이 스크립트는 그 축으로만 조건을 바꿔 학습 조건(uniform) 대비 얼마나 잃는지 잰다.

K=6으로만 잰다. 완전탐색 최적해가 있어야 "최적 대비 몇 %"가 추정이 아니라
사실이 되기 때문이다.

같은 표에 고전 기준선 두 개(순차 그리디, best-of-N 무작위)를 함께 싣는다.
학습 모델이 그 둘보다 못한 조건이 있다면 그건 숨길 게 아니라 결과다.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import placement
from decoding import DEFAULT_TOP_N, decode_scores
from experiment_config import NOISE_POWER, POWER_CANDIDATES, RANDOM_SEED, RESULTS_DIR
from fullsearch import FullSearch
from gnn import PowerControlGNN, normalize_channel
from heuristics import best_of_n_random, evaluate_many, greedy_activation

ON_THRESHOLD = 1e-9
DEFAULT_CHECKPOINT = Path("results_mixed_server/gnn_model.pt")


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    objective = checkpoint.get("objective", "sum")
    if objective != "sum":
        raise SystemExit(f"이 스크립트는 합용량 모델 전용입니다 (objective={objective}).")
    model = PowerControlGNN(num_candidates=len(POWER_CANDIDATES))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["input_mean"], checkpoint["input_std"]


def model_powers(model, H, mean, std, top_n):
    with torch.no_grad():
        tensor = torch.tensor(H, dtype=torch.float32)
        scores = model(normalize_channel(tensor, mean, std)).numpy()
    H_flat = H.reshape(len(H), -1)
    return {budget: decode_scores(scores, H_flat, joint_head=False, top_n=budget)
            for budget in (1, top_n)}


def capacities(H, powers):
    """샘플마다 전력벡터 하나씩일 때의 합용량."""
    desired = powers * np.diagonal(H, axis1=1, axis2=2)
    interference = np.einsum("nkm,nm->nk", H, powers) - desired
    return np.log2(1.0 + desired / (NOISE_POWER + interference)).sum(axis=1)


def link_sir_db(H):
    desired = np.diagonal(H, axis1=1, axis2=2)
    return 10.0 * np.log10(desired / (H.sum(axis=2) - desired))


def evaluate_distribution(model, mean, std, rng, distribution, routers, samples,
                          top_n, random_tries):
    H, _, _ = placement.generate(rng, samples, routers, distribution)
    # 완전탐색은 이 함수에서 가장 비싼 부분이므로 한 번만 돌리고 전력까지 받는다.
    optimum, optimum_powers = FullSearch(routers, POWER_CANDIDATES, NOISE_POWER).best_many(H)

    powers = model_powers(model, H, mean, std, top_n)
    rows = {
        "GNN argmax": powers[1],
        f"GNN 상위 {top_n}개": powers[top_n],
    }
    greedy, _ = evaluate_many(H, greedy_activation)
    rows["순차 그리디"] = greedy
    sampled, _ = evaluate_many(H, best_of_n_random, tries=random_tries, rng=rng)
    rows[f"best-of-{random_tries}"] = sampled
    rows["전부 최대"] = np.ones((samples, routers))

    results = []
    for name, chosen in rows.items():
        achieved = capacities(H, chosen)
        results.append({
            "distribution": distribution,
            "method": name,
            "ratio": float(np.mean(achieved / optimum)),
            "worst_ratio": float(np.min(achieved / optimum)),
            "active": float(np.mean((chosen > ON_THRESHOLD).sum(axis=1))),
        })
    optimum_active = float(np.mean((optimum_powers > ON_THRESHOLD).sum(axis=1)))
    return results, float(np.median(link_sir_db(H))), optimum_active


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--routers", type=int, default=6)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N)
    parser.add_argument("--random-tries", type=int, default=100)
    parser.add_argument("--output", type=Path,
                        default=RESULTS_DIR / "placement_robustness.csv")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED,
                        help="배치 생성 seed. 모델(checkpoint) seed와는 별개다.")
    args = parser.parse_args()

    model, mean, std = load_model(args.checkpoint)
    rng = np.random.default_rng(args.seed)

    print(f"K={args.routers}, 분포당 {args.samples}샘플, 기준은 완전탐색 최적해")
    print(f"{'분포':<11}{'링크 SIR':>10}{'최적 ON':>9}  " +
          "".join(f"{name:>14}" for name in
                  ["GNN argmax", f"GNN 상위{args.top_n}", "순차 그리디",
                   f"best-of-{args.random_tries}", "전부 최대"]))

    rows = []
    for distribution in placement.DISTRIBUTIONS:
        results, sir, optimum_active = evaluate_distribution(
            model, mean, std, rng, distribution, args.routers, args.samples,
            args.top_n, args.random_tries)
        for record in results:
            record["median_link_sir_db"] = sir
            record["optimum_active"] = optimum_active
        rows.extend(results)
        print(f"{distribution:<11}{sir:>9.1f}dB{optimum_active:>9.2f}  " +
              "".join(f"{record['ratio']:>13.2%} " for record in results))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {args.output}")


if __name__ == "__main__":
    main()
