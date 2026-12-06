"""라우터를 어떤 패턴으로 놓을 것인가.

지금까지 배치 조건을 바꾼다는 것은 **기기**를 자기 라우터 가까이 당기는 것
(페어링 반경)뿐이었다. 라우터 자체는 항상 전 영역에 고르게 뿌렸다. 그런데 실제
설치는 고르지 않다. 한 층에 몰리거나, 복도를 따라 줄로 서거나, 격자로 깔리거나,
건물 한 구석에 밀집한다. 이건 페어링 반경과는 **다른 축**이고, 모델이 본 적 없는
기하 구조로 일반화되는지를 따로 물어야 한다.

주의: 줄과 격자를 좌표 공식 그대로 쓰면 샘플마다 라우터 위치가 완전히 같아져서,
모델이 그 좌표를 외워도 점수가 나온다. 그러면 일반화 시험이 아니게 된다. 그래서
모든 패턴에 지터를 주고, 줄과 격자는 샘플마다 회전·평행이동한다.
"""

import numpy as np

from experiment_config import AREA_SIZE, MIN_DISTANCE, PATHLOSS_EXPONENT


DISTRIBUTIONS = ("uniform", "clustered", "linear", "grid", "corner")

# 패턴을 샘플마다 흔드는 정도. 패턴의 성격은 남기고 좌표 암기는 막을 만큼만 준다.
JITTER = AREA_SIZE / 50.0


def _rotate(points, angle, centre):
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos, -sin], [sin, cos]])
    return (points - centre).dot(rotation.T) + centre


def router_positions(rng, sample_count, routers, distribution):
    """[samples, routers, 2] 라우터 좌표.

    uniform    전 영역 균일. 지금까지의 기본값이다.
    clustered  한 점 주위에 정규분포로 몰린다. 한 층/한 방에 모여 있는 설치.
    linear     한 줄로 선다. 복도나 도로를 따라 놓은 설치.
    grid       격자로 깔린다. 층 단위 계획 설치.
    corner     영역의 한 모서리 안에 몰린다. 가장 간섭이 심한 극단.
    """
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"Unknown distribution {distribution!r}. Use {DISTRIBUTIONS}.")

    if distribution == "uniform":
        return rng.uniform(0.0, AREA_SIZE, size=(sample_count, routers, 2))

    if distribution == "clustered":
        centre = rng.uniform(AREA_SIZE * 0.3, AREA_SIZE * 0.7, size=(sample_count, 1, 2))
        spread = rng.normal(0.0, AREA_SIZE / 10.0, size=(sample_count, routers, 2))
        return np.clip(centre + spread, 0.0, AREA_SIZE)

    if distribution == "corner":
        quadrant = rng.integers(0, 2, size=(sample_count, 1, 2)) * (AREA_SIZE * 0.75)
        inside = rng.uniform(0.0, AREA_SIZE / 4.0, size=(sample_count, routers, 2))
        return np.clip(quadrant + inside, 0.0, AREA_SIZE)

    # 줄과 격자는 결정적인 틀을 만든 뒤 샘플마다 회전·평행이동·지터를 준다.
    if distribution == "linear":
        along = np.linspace(0.0, AREA_SIZE, routers)
        base = np.column_stack([along, np.full(routers, AREA_SIZE / 2.0)])
    else:
        side = int(np.ceil(np.sqrt(routers)))
        axis = np.linspace(0.0, AREA_SIZE, side)
        x, y = np.meshgrid(axis, axis)
        base = np.column_stack([x.ravel(), y.ravel()])[:routers]

    centre = np.full(2, AREA_SIZE / 2.0)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=sample_count)
    shift = rng.uniform(-AREA_SIZE / 10.0, AREA_SIZE / 10.0, size=(sample_count, 1, 2))
    jitter = rng.normal(0.0, JITTER, size=(sample_count, routers, 2))

    positions = np.stack([_rotate(base, angle, centre) for angle in angles])
    return np.clip(positions + shift + jitter, 0.0, AREA_SIZE)


def device_positions(rng, routers_xy, pairing_radius):
    """기기 좌표. 반경이 None이면 전 영역 균일, 아니면 자기 라우터 원판 안."""
    sample_count, routers, _ = routers_xy.shape
    if pairing_radius is None:
        return rng.uniform(0.0, AREA_SIZE, size=(sample_count, routers, 2))

    angle = rng.uniform(0.0, 2.0 * np.pi, size=(sample_count, routers))
    # sqrt를 씌워야 원판 넓이에 대해 고르게 뽑힌다. 안 하면 중심에 몰린다.
    radius = pairing_radius * np.sqrt(rng.uniform(0.0, 1.0, size=(sample_count, routers)))
    offset = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
    return np.clip(routers_xy + offset, 0.0, AREA_SIZE)


def channel_gain(routers_xy, devices_xy):
    """H[k, m] = 라우터 m에서 기기 k로 가는 전력 이득. 제곱하지 않는다."""
    displacement = devices_xy[:, :, np.newaxis, :] - routers_xy[:, np.newaxis, :, :]
    distances = np.maximum(np.linalg.norm(displacement, axis=-1), MIN_DISTANCE)
    return 1.0 / distances ** PATHLOSS_EXPONENT


def generate(rng, sample_count, routers, distribution, pairing_radius=None):
    """한 조건의 채널 묶음. [samples, routers, routers]."""
    routers_xy = router_positions(rng, sample_count, routers, distribution)
    devices_xy = device_positions(rng, routers_xy, pairing_radius)
    return channel_gain(routers_xy, devices_xy), routers_xy, devices_xy
