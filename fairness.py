"""무엇을 '최선'으로 볼지 정하는 목적함수들.

프로젝트는 원래 합용량 하나만 최대화했다. 그 목적함수에는 문턱이 없어서, 간섭이
심한 배치에서는 소수의 링크에 전력을 몰아주고 나머지를 끄는 것이 최적해가 된다
(9.26절). 비례공정은 꺼진 링크에 log(0) = -inf 를 주므로 아무도 끌 수 없고,
대신 합용량을 일부 내준다.

두 목적함수는 서로를 대체하지 않는다. 같은 시스템 모델 위의 **두 운영점**이고,
어느 쪽을 쓸지는 배치 조건과 서비스 요구사항이 정한다.

SINR과 용량 정의는 프로젝트 전체와 같다.
  SINR_k = P_k H[k,k] / (N + sum_{m!=k} P_m H[k,m])
  C_k    = log2(1 + SINR_k)
H는 이미 전력 이득이므로 제곱하지 않는다.
"""

import numpy as np

from experiment_config import NOISE_POWER, POWER_CANDIDATES


SUM = "sum"
FAIR = "fair"
OBJECTIVES = (SUM, FAIR)


def candidate_powers(objective):
    """목적함수가 쓸 수 있는 전력 후보.

    비례공정은 어떤 라우터도 끌 수 없다. log(0) = -inf 라 전력 0을 포함한 벡터는
    전부 탈락하기 때문이다. 그래서 탐색 공간이 5^K가 아니라 4^K가 되고, 이는
    근사가 아니라 정확한 축소다.
    """
    if objective == FAIR:
        return POWER_CANDIDATES[POWER_CANDIDATES > 0]
    return POWER_CANDIDATES


def link_capacities(H, power_vectors, noise_power=NOISE_POWER):
    """채널 하나에 대한 여러 전력벡터의 **라우터별** 용량. [vectors, K]."""
    H = np.asarray(H)
    power_vectors = np.asarray(power_vectors)
    desired = power_vectors * np.diag(H)[np.newaxis, :]
    interference = power_vectors.dot(H.T) - desired
    return np.log2(1.0 + np.maximum(desired / (noise_power + interference), 0.0))


def sample_link_capacities(H_rows, power_rows, k, noise_power=NOISE_POWER):
    """샘플마다 전력벡터 하나씩일 때의 라우터별 용량. [samples, K].

    `communication.compute_sample_capacities`와 같은 계산이되 합치기 전 값을
    돌려준다. 합을 내면 그 함수와 일치해야 하며, 테스트가 이를 검사한다.
    """
    H = np.asarray(H_rows).reshape(-1, k, k)
    P = np.asarray(power_rows)
    if P.shape != (H.shape[0], k):
        raise ValueError(f"Expected power shape {(H.shape[0], k)}, got {P.shape}.")

    desired = P * np.diagonal(H, axis1=1, axis2=2)
    interference = np.einsum("nkm,nm->nk", H, P) - desired
    sinr = desired / (noise_power + interference)
    if np.any(sinr < -1e-10) or not np.all(np.isfinite(sinr)):
        raise ValueError("Batch SINR contains invalid values.")
    return np.log2(1.0 + np.maximum(sinr, 0.0))


def score_from_link_capacities(objective, capacities):
    """라우터별 용량에서 목적함수 값으로. 마지막 축을 따라 줄인다."""
    if objective == SUM:
        return capacities.sum(axis=-1)
    if objective == FAIR:
        # 꺼진 링크 하나가 전체를 탈락시킨다. 비교에만 쓰이므로 -inf로 둔다.
        with np.errstate(divide="ignore"):
            logs = np.where(capacities > 0.0, np.log(capacities), -np.inf)
        return logs.sum(axis=-1)
    raise ValueError(f"Unknown objective {objective!r}. Use one of {OBJECTIVES}.")


def objective_values(objective, H, power_vectors, noise_power=NOISE_POWER):
    """채널 하나에 대한 여러 전력벡터의 목적함수 값. [vectors]."""
    return score_from_link_capacities(
        objective, link_capacities(H, power_vectors, noise_power)
    )


def sample_objective_values(objective, H_rows, power_rows, k, noise_power=NOISE_POWER):
    """샘플마다 전력벡터 하나씩일 때의 목적함수 값. [samples]."""
    return score_from_link_capacities(
        objective, sample_link_capacities(H_rows, power_rows, k, noise_power)
    )


def label_filename(objective, split):
    """목적함수별 라벨 파일 이름. 합용량 라벨은 기존 이름을 그대로 쓴다."""
    if objective == SUM:
        return f"label_{split}.dat"
    return f"label_{objective}_{split}.dat"


def service_summary(capacities, useful_bits=1.0, on_threshold=1e-9):
    """운영점을 비교할 때 쓰는 지표들.

    합용량만으로는 두 운영점을 비교할 수 없다. 켜진 링크 수, 가장 약한 링크,
    그리고 실제로 쓸 만한 속도를 받는 링크 수를 같이 본다.
    """
    return {
        "sum_capacity": float(capacities.sum(axis=-1).mean()),
        "active": float((capacities > on_threshold).sum(axis=-1).mean()),
        "weakest": float(capacities.min(axis=-1).mean()),
        "useful": float((capacities >= useful_bits).sum(axis=-1).mean()),
    }
