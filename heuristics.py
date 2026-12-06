"""완전탐색과 학습 모델 사이를 메우는 고전 기준선들.

지금까지 비교군이 완전탐색, 국소 탐색, 전부 최대 출력, 무작위뿐이었다. 앞의 둘은
너무 좋고 뒤의 둘은 너무 나빠서, "평범한 공학적 방법은 어디쯤인가"에 답할 수
없었다. 여기 둘은 그 중간을 채운다. 둘 다 모델도 라벨도 쓰지 않는다.

- 순차 그리디: 라우터를 하나씩 보면서 그 시점의 합용량을 가장 키우는 전력을
  고정한다. 통신 쪽에서 가장 먼저 떠올리는 방법이고, 켜는 순서에 따라 답이
  달라진다는 약점이 있다.
- best-of-N 무작위: 무작위 전력벡터 N개를 뽑아 그중 최선을 고른다. "운에 맡기면
  얼마나 되나"의 기준선이며, N을 키우면 완전탐색에 수렴한다.

둘 다 최적해의 **하한**이다. 완전탐색이 가능한 구간에서는 그 사실을 검사로
확인한다(tests 참고).
"""

import numpy as np

from experiment_config import NOISE_POWER, POWER_CANDIDATES


DEFAULT_RANDOM_TRIES = 100


def sum_capacity(H, powers, noise_power=NOISE_POWER):
    """전력벡터 하나의 합용량. H는 이미 전력 이득이므로 제곱하지 않는다."""
    desired = powers * np.diag(H)
    interference = H.dot(powers) - desired
    return float(np.log2(1.0 + desired / (noise_power + interference)).sum())


def greedy_activation(H, candidates=POWER_CANDIDATES, noise_power=NOISE_POWER,
                      order=None):
    """라우터를 하나씩 보며 그 시점의 합용량을 최대화하는 전력을 고정한다.

    `order`로 보는 순서를 바꿀 수 있다. 순서에 따라 답이 달라지는 것이 이 방법의
    성질이라, 순서를 인자로 드러내 두는 편이 정직하다.

    켜는 것이 합용량을 떨어뜨리면 그 라우터는 0으로 남는다. 간섭이 심한 배치에서
    자동으로 링크 선택이 일어나는 셈이다.
    """
    routers = H.shape[0]
    powers = np.zeros(routers)
    best = sum_capacity(H, powers, noise_power)

    for router in (range(routers) if order is None else order):
        chosen, chosen_capacity = powers[router], best
        for candidate in candidates:
            powers[router] = candidate
            capacity = sum_capacity(H, powers, noise_power)
            if capacity > chosen_capacity:
                chosen, chosen_capacity = candidate, capacity
        powers[router] = chosen
        best = chosen_capacity
    return powers, best


def best_of_n_random(H, candidates=POWER_CANDIDATES, tries=DEFAULT_RANDOM_TRIES,
                     noise_power=NOISE_POWER, rng=None):
    """무작위 전력벡터 `tries`개 중 합용량이 가장 큰 것.

    전부 끈 벡터를 출발점으로 둔다. 그래야 모든 시도가 나쁠 때도 합용량 0이라는
    말이 되는 답이 나오고, 반환값이 항상 실제로 평가된 벡터가 된다.
    """
    rng = np.random.default_rng() if rng is None else rng
    routers = H.shape[0]
    best_powers = np.zeros(routers)
    best = sum_capacity(H, best_powers, noise_power)

    for _ in range(tries):
        powers = rng.choice(candidates, size=routers)
        capacity = sum_capacity(H, powers, noise_power)
        if capacity > best:
            best_powers, best = powers, capacity
    return best_powers, best


def evaluate_many(H_batch, method, **kwargs):
    """배치 전체에 대해 기준선 하나를 돌려 전력과 합용량을 돌려준다."""
    powers = np.zeros((len(H_batch), H_batch.shape[1]))
    capacities = np.zeros(len(H_batch))
    for index, H in enumerate(H_batch):
        powers[index], capacities[index] = method(H, **kwargs)
    return powers, capacities
