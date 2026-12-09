# AI 기반 다중 라우터 IoT 네트워크 송신 전력 제어

같은 주파수를 쓰는 라우터 여러 대가 각자 IoT 디바이스 하나와 통신할 때, 각 라우터의
송신 전력을 얼마로 해야 네트워크 전체의 합용량이 최대가 되는지를 AI로 정하는
졸업프로젝트입니다.

라우터 수가 적으면 모든 전력 조합을 세어 최적해를 구할 수 있으므로, 모든 방법을
**"완전탐색 최적 대비 몇 %"** 로 평가합니다.

| 무엇을 확인했나 | 결과 |
|---|---|
| 전부 최대 출력으로 송신하면 | 최적의 28.3% (라우터 6대) |
| 지도 DNN, 라우터별로 따로 고르면 | 90.98% |
| 같은 모델, 상위 10개 조합을 실제 용량으로 재평가하면 | 99.88% (재학습 없음) |
| 라우터 수에 무관한 GNN, 8대까지 학습하고 20대에 적용하면 | 99.84%, 결정 1회 0.57 ms |
| 같은 20대에서 완전탐색은 | 결정 1회에 약 108일 (환산값) |

실험 조건, 결정 근거, 결과 경로는 모두 [`PROJECT_PROGRESS.md`](PROJECT_PROGRESS.md)에
날짜별로 기록되어 있습니다.

---

## 사용 방법

목적에 따라 세 가지 길이 있습니다.

| 하고 싶은 것 | 필요한 것 | 걸리는 시간 |
|---|---|---|
| [시뮬레이터를 직접 조작해 본다](#1-시뮬레이터-실행) | Python 3 (설치 패키지 없음) | 1분 |
| [측정된 결과를 대시보드로 본다](#2-결과-대시보드) | Python 3 (설치 패키지 없음) | 1분 |
| [실험을 처음부터 다시 돌린다](#3-실험-재현) | Python 3.9 이상, PyTorch | 라우터 6대 기본 파이프라인은 CPU로도 가능 |

### 0. 저장소 받기

```bash
git clone https://github.com/kkiiimmm/Capstone-Project.git
```

```bash
cd Capstone-Project
```

### 1. 시뮬레이터 실행

**설치 없이 바로 열기** : <https://kkiiimmm.github.io/Capstone-Project/web/simulator.html>

위 주소는 저장소의 `main` 브랜치를 GitHub Pages로 그대로 보여 주는 것입니다. 계산은 모두
브라우저 안에서 이루어지며 별도 서버는 없습니다. 아래는 저장소를 내려받아 자기 컴퓨터에서
실행하는 방법입니다.

학습된 모델(`web/model.json`, `web/model.weights.bin`, 합계 416 KB)이 저장소에 들어
있어서 PyTorch 없이 바로 실행됩니다. 브라우저가 모듈과 모델 파일을 불러와야 하므로
파일을 더블클릭해서 열면 안 되고, 로컬 서버를 띄워야 합니다.

```bash
python3 -m http.server 8731 --bind 127.0.0.1
```

서버를 띄운 그 컴퓨터의 브라우저에서 <http://127.0.0.1:8731/web/simulator.html> 을 엽니다.
이 주소는 서버가 켜져 있는 동안에만, 그 컴퓨터에서만 열립니다.

**화면 사용법**

| 조작 | 일어나는 일 |
|---|---|
| 라우터(사각형)나 디바이스(원)를 끌어 옮긴다 | 채널을 다시 계산하고 모든 방법이 전력을 다시 정한다 |
| **라우터 수** 슬라이더 (2~20) | 8대까지는 완전탐색 최적해가 함께 나온다. 그 위에서는 완전탐색이 빠지고 기준이 국소 탐색으로 바뀐다 |
| **배치** 선택 | 근접 페어링(현실적 IoT, 기본값) / 무작위(간섭이 가장 심함) / 밀집 페어링(이웃 간섭 강함) |
| **서비스 기준** 선택 (SINR 0/10/20 dB) | 지도에 칠해지는 서비스 영역의 기준을 바꾼다 |
| **다시 배치** | 같은 조건으로 새 배치를 뽑는다 |
| **배치 100개 평가** | 같은 조건의 배치 100개에서 평균, 표준편차, 최악값을 낸다 |

**결과 표 읽는 법**

- `합 용량`: 그 방법이 고른 전력으로 계산한 합용량(bit/s/Hz)입니다.
- `기준 대비`: 완전탐색 최적해(8대 이하) 또는 국소 탐색의 최선(9대 이상) 대비 비율입니다.
- `ms`: 그 방법이 답을 내는 데 걸린 시간입니다.
- `ON`: 켠 라우터 수입니다.
- 표 아래의 색 칸은 GNN이 고른 라우터별 **전력 / 링크 SINR / 용량**입니다.

**처음 볼 때 권하는 순서**

1. 배치를 `무작위`, 라우터 6대로 두고 All-max와 GNN의 합용량을 비교합니다.
2. 라우터 하나를 끌어서 켜고 끄는 선택이 바뀌는 것을 봅니다.
3. 라우터 수를 12대로 올려 완전탐색 행이 계산을 포기하는 것을 봅니다.
4. `배치 100개 평가`로 한 번의 운이 아닌지 확인합니다.

**이식 검증**

브라우저용 코드가 PyTorch와 같은 답을 내는지는 같은 서버의
<http://127.0.0.1:8731/web/verify.html> 에서 확인합니다. 모든 행이 "통과"여야 합니다.

### 2. 결과 대시보드

같은 서버에서 <http://127.0.0.1:8731/dashboard/> 를 엽니다. 방법별 최적 대비 비율,
디코딩 비교, seed 안정성, 라우터 수 외삽 결과를 보여 주며 시뮬레이터와 서로 링크되어
있습니다. 대시보드는 검증을 통과한 결과 파일만 표시합니다.

### 3. 실험 재현

#### 환경 준비

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
```

통신 수식과 메타데이터 자동 테스트를 먼저 돌려 환경을 확인합니다.

```bash
python -m pytest
```

#### 기본 파이프라인 (라우터 6대)

아래 순서를 지켜야 합니다. 모든 스크립트가 설정 서명(signature)을 확인해서, 다른
조건으로 만든 데이터·모델·결과가 섞이면 실행을 거부합니다.

| 순서 | 명령 | 하는 일 |
|---:|---|---|
| 1 | `python 01_generate_H.py` | 라우터·디바이스 위치와 채널 이득 행렬 생성 |
| 2 | `python 02_fullsearch_power.py` | 완전탐색으로 최적 전력 라벨 생성 (MATLAB `fullsearch_power.m`과 동일, 둘 중 하나만) |
| 3 | `python 03_train_dnn.py` | 지도 DNN 학습·평가 |
| 4 | `python 04_train_unsupervised_dnn.py` | 비지도 DNN 학습·평가 |
| 5 | `python 05_train_dqn.py` | joint DQN 학습·평가 |
| 5 | `python 05b_train_branching_dqn.py` | 분해형(branching) DQN 학습·평가 |
| 6 | `python 06_compare_methods.py` | 모든 방법 요약. 학습 모델은 독립 argmax와 상위 N개 디코딩 두 가지로 보고 |
| 7 | `python validate_experiment.py` | 모든 모델과 결과가 현재 설정에 속하는지 검증 |
| 8 | `python 07_ber_simulation.py` | 방법별 BPSK 비트 오류율 |
| 8 | `python 08_shannon_throughput.py` | 방법별 Shannon 처리량 |
| 9 | `python 09_generate_figures.py` | 그림 생성 (`figures/`) |
| 9 | `python 10_export_dashboard_data.py` | 대시보드 데이터 내보내기 |

`06` 이후에는 아래 분석을 순서 상관없이 따로 돌릴 수 있습니다.

| 명령 | 답하는 질문 |
|---|---|
| `python 11_energy_analysis.py` | 각 방법은 송신 전력을 얼마나 쓰는가 |
| `python 12_scalability_benchmark.py` | 왜 완전탐색을 그냥 쓰면 안 되는가 (`--k-values`, 기본 `6 8 10`) |
| `python 13_topn_decoding.py` | 독립 argmax로 잃는 것이 얼마인가 |
| `python 14_constant_sensitivity.py` | 실험 상수를 바꾸면 결과가 얼마나 달라지는가 |
| `python 25_case_studies.py` | 최악 배치를 포함한 개별 사례에서 무슨 일이 일어나는가 |

`12`는 벽시계 시간을 재므로 다른 작업이 없는 상태에서 실행합니다.

#### 라우터 수에 무관한 GNN

```bash
python 17_generate_variable_k.py --k-values 4 5 6 7 8 --pairing-radius-range 5 50 --output-root data_mixed
```

```bash
python 18_train_gnn.py --data-root data_mixed --output-dir results_mixed
```

```bash
python 20_distribution_shift.py --checkpoint results_mixed/gnn_model.pt --output-dir results_mixed
```

데이터 생성 약 1분, 학습 약 7분, 평가 약 10분입니다(CPU 8스레드 기준). 학습한 모델을
시뮬레이터에 실으려면 웹용으로 내보냅니다.

```bash
python 21_export_web_model.py --checkpoint results_mixed/gnn_model.pt
```

저장소에 들어 있는 웹 모델은 `results_mixed_server/gnn_model.pt`에서 내보낸 것입니다.

#### 공통 실행 옵션

`03`, `04`, `05` 스크립트는 같은 옵션을 받습니다.

```text
--device auto|cpu|cuda
--seed INTEGER
--batch-size INTEGER
--output-dir PATH
```

DNN 스크립트는 `--epochs`, DQN은 `--episodes`를 추가로 받습니다. `auto`는 CUDA가 있으면
CUDA를, 없으면 CPU를 고릅니다. 체크포인트와 메타데이터에는 사용한 장치, PyTorch/CUDA
버전, GPU 이름, 학습 seed가 기록됩니다.

#### 서버에서 다중 seed 반복

코드 수정, 테스트, 그림, 대시보드 작업은 로컬에서 합니다. 채널 생성, 완전탐색,
후처리(`01`, `02`, `06`~`10`)는 NumPy/CPU 작업이고, 서버는 주로 `03`~`05`의 반복 학습에
씁니다.

H100 서버에서는 공용 환경을 재사용하지 말고 프로젝트 전용 환경을 만든 뒤, 고정된
PyTorch 2.5.1의 CUDA 12.4 빌드를 먼저 설치합니다.

```bash
python3 -m venv .venv-capstone
source .venv-capstone/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

NVIDIA 드라이버가 CUDA 13.0으로 보여도 PyTorch wheel이 자체 CUDA 12.4 런타임을
가지고 있습니다. 본 실행 전에 PyTorch가 GPU를 실제로 보는지 확인합니다.

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

먼저 짧은 스모크 테스트를 돌립니다. 출력은 `results/`와 분리됩니다.

```bash
python run_server_experiments.py --device cuda --smoke-test --output-root server_runs/smoke
```

그다음 독립 seed 세 개로 본 실험을 돌립니다.

```bash
python run_server_experiments.py --device cuda --seeds 42 123 2026 --batch-size 128 --output-root server_runs/full
```

결과는 `server_runs/full/seed_<seed>/`에 쓰입니다. seed별 용량·비율·소요 시간은
`seed_summary.csv`, 평균과 표준편차는 `aggregate_summary.csv`, 실행 전체 정보는
`run_manifest.json`에 남습니다. 대용량 체크포인트가 실수로 커밋되지 않도록
`server_runs/`는 Git에서 제외되어 있습니다.

---

## 시스템 모델

- 라우터 `K`대와 IoT 디바이스 `K`대가 있습니다.
- 라우터 `k`는 디바이스 `k`와 통신합니다.
- `H[k, m]`은 라우터 `m`에서 디바이스 `k`로 가는 채널 이득입니다.
- `H`는 이미 전력 이득(경로손실 척도)이며 진폭이 아닙니다. 따라서 SINR과 용량 계산에
  그대로 쓰고 **제곱하지 않습니다.**

SINR:

```text
SINR_k = P_k * H[k,k] / (N + sum_{m != k} P_m * H[k,m])
```

합용량:

```text
C_sum = sum_k log2(1 + SINR_k)
```

## 주요 설정

공통 실험 상수는 `experiment_config.py` 한 곳에서만 정의합니다.

| 상수 | 뜻 | 기본값 |
|---|---|---|
| `K` | 라우터·디바이스 수 | 6 |
| `AREA_SIZE` | 시뮬레이션 영역 한 변 | 100 |
| `PATHLOSS_EXPONENT` | 경로손실 지수 | 3.0 |
| `MIN_DISTANCE` | 이득 발산을 막는 최소 거리 | 1.0 |
| `TRAIN_SAMPLE_COUNT` | 학습 샘플 수 | 10,000 |
| `TEST_SAMPLE_COUNT` | 테스트 샘플 수 | 2,000 |
| `RANDOM_SEED` | 데이터 생성 seed | 42 |

### 이산 전력 후보

모든 방법(완전탐색, DNN, DQN, GNN)이 같은 후보 집합을 씁니다.

```text
[0.0, 0.25, 0.5, 0.75, 1.0]
```

`0.0`은 그 라우터를 **끄는** 선택입니다. 간섭이 지배하는 네트워크에서는 약하거나
간섭을 많이 주는 링크를 끄고 깨끗한 일부만 서비스하는 것이 합용량 최적인 경우가
많습니다. 그래서 이 문제는 전력 조절이면서 동시에 링크 선택 문제입니다. 기본
데이터에서 완전탐색 최적해는 6대 중 평균 약 1.4대만 켭니다. 분석에 쓰는
`ON_THRESHOLD = 1e-5`는 OFF(`0.0`)와 ON(`0.25` 이상)을 구분합니다.

> `POWER_CANDIDATES`를 바꾸면 라벨을 반드시 다시 만들어야 합니다
> (`02_fullsearch_power.py` 또는 `fullsearch_power.m`). 지도 DNN과 모든 최적 대비
> 비율이 그 라벨을 기준으로 계산되기 때문입니다.

## 방법

### DNN의 전력 출력

`K = 6`, 후보 5개일 때 각 네트워크는 `6 x 5 = 30`개의 로짓을 냅니다. 이를
`[batch, 6, 5]`로 바꾼 뒤 라우터마다 후보 5개에 대해 softmax를 따로 적용하므로, 각
라우터가 후보 하나를 독립적으로 고릅니다.

- **지도 DNN** (`03`): 완전탐색이 구한 후보 인덱스에 대해 교차 엔트로피로 학습합니다.
- **비지도 DNN** (`04`): 라벨을 쓰지 않습니다. softmax 확률로 미분 가능한 기댓값
  전력(soft)을 만들어 합용량을 직접 최대화합니다. soft 전력은 `[0, 1]`의 연속
  완화값이라 이산 완전탐색 최적을 조금 넘을 수 있습니다(`soft_ratio > 1` 가능). 공정한
  비교는 이산 후보로 제한된 hard(argmax) 전력으로 합니다.
- **DQN** (`05`): 전력 벡터 전체를 행동 하나로 봅니다. 후보 5개, `K = 6`이면 행동
  공간은 `5^6 = 15625`입니다. `GAMMA = 0`인 1단계 문맥 밴딧이며 선택한 행동의 합용량을
  보상으로 학습합니다. 행동 공간이 커서 에피소드가 많이 필요하고 학습 방법 중 가장
  약합니다.
- **Branching DQN** (`05b`): 같은 1단계 설정에서 라우터마다 Q-head를 따로 둡니다.
  출력은 `5^K = 15625` 대신 `K x 5 = 30`개입니다. 탐색은 라우터별 epsilon-greedy이고
  나머지 하이퍼파라미터는 `05`와 같아서 구조의 효과만 분리됩니다. `--reward`로 각
  head가 회귀하는 값을 고릅니다.
  - `global` (기본): 공유된 합용량입니다. 라우터를 켜면 자기 전송률은 오르고 간섭
    피해는 *다른* head에 떨어지므로, 모든 라우터가 켜는 쪽을 이득으로 읽어 너무 많은
    링크가 살아남습니다.
  - `difference`: `C(a) - C(a에서 라우터 k만 끈 것)`, 즉 그 라우터의 정확한 한계
    기여분입니다. 남에게 준 피해가 자기에게 돌아옵니다.

### 디코딩이 결과를 바꾼다

라우터별 독립 argmax로 보면 출력을 분해하는 것이 손해처럼 보입니다. 3-seed 평균에서
joint DQN은 완전탐색 최적의 88.0%에 닿지만, branching 변형은 에피소드를 4배
(200,000 대 50,000) 줘도 82~84%에 머뭅니다.

그 차이의 대부분은 모델이 아니라 디코딩에서 옵니다. 독립 argmax는 "라우터 1과 2 중
정확히 하나만 켠다" 같은 결합 선택을 표현하지 못합니다. 점수 합이 큰 전력 벡터 상위
10개를 실제 합용량으로 재평가하면(`decoding.py`) branching + global(200,000
에피소드)은 95.6%가 되어, 같은 디코딩의 joint DQN 91.8%를 앞섭니다. joint DQN은 이미
벡터 전체에 점수를 매기므로 +3.8%p만 오르고, 그래서 대조군 역할을 합니다. 단 같은
50,000 에피소드 예산에서는 joint DQN이 여전히 앞서므로(91.8% 대 86.9%), 이 역전은
학습량 4배 차이와 함께 인용해야 합니다.

따라서 정확도와 확장성은 직접 맞바뀌지 않습니다. 분해된 출력은 `K x 5`로 유지되지만
결합 출력은 `5^K`개가 필요하고(`K = 10`에서 7.81 GB), 상위 N개 탐색 비용은 `5^K`와
무관하게 `O(N x K)`입니다. 디코딩 손실은 간섭 현상이며 링크 SIR이 좋아질수록
줄어듭니다(지도 DNN 기준 -12.3 dB에서 8.3%p, +17.1 dB에서 1.7%p). 전체 비교는
`PROJECT_PROGRESS.md` 9절에 있습니다.

### 라우터 수에 무관한 GNN

`gnn.py`는 간섭 그래프 위의 메시지 전달 모델입니다. 라우터 k와 그 디바이스가 노드
하나이고 `H[k, k]`를 특징으로 가지며, m에서 k로 가는 엣지가 `H[k, m]`을 싣습니다.
가중치가 `K`에 의존하지 않으므로 한 번 학습한 모델이 어떤 라우터 수에서도 동작합니다.
시뮬레이터에 들어 있는 모델이 이것입니다.

### 기준선

`06`, `07`, `08`은 AI가 아닌 기준선도 함께 보고합니다.

- **All-max**: 모든 라우터가 최대 후보 전력 `1.0`으로 송신합니다.
- **Random**: 라우터마다 후보를 균등 무작위로 고릅니다(샘플마다 새로 뽑음).
- **순차 그리디**, **best-of-100**: 학습 없는 평범한 공학적 방법이 어디에 놓이는지
  보여 주는 약한 기준선입니다(`heuristics.py`).
- **국소 탐색**: 다중 재시작 국소 탐색입니다(`localsearch.py`). 완전탐색이 불가능한
  라우터 수에서 평가 기준으로 씁니다.

## 파일 구성

### 공통 모듈

| 파일 | 역할 |
|---|---|
| `experiment_config.py` | 네트워크·전력·잡음·seed·산출물 경로의 단일 출처 |
| `communication.py` | 모든 Python 방법이 공유하는 SINR·용량 계산 |
| `fullsearch.py` | 임의 라우터 수에 대한 완전탐색. 채널 묶음을 캐시 크기만큼의 후보 조각에 대해 평가해서 큰 `K`에서 병렬화된다 |
| `decoding.py` | 모델 점수를 전력 벡터 하나로 바꾼다. 독립 argmax 또는 상위 N개 재평가. 힙을 써서 비용이 `5^K`가 아니라 N과 K에 비례한다 |
| `gnn.py` | 라우터 수에 무관한 메시지 전달 모델 |
| `localsearch.py` | 단일·쌍 이동을 쓰는 다중 재시작 국소 탐색 |
| `heuristics.py` | 순차 그리디, best-of-100 |
| `placement.py` | 라우터 배치 분포 5종 |
| `fairness.py` | 비교하는 목적함수(합용량, 비례공정). 같은 SINR·용량 정의 위에서 계산 |
| `artifact_metadata.py` | 호환되지 않는 실행의 데이터·모델·결과가 섞이지 않게 막는다 |
| `training_utils.py` | CPU/CUDA 선택, 학습 seed 설정, 사용한 런타임/GPU 기록 |
| `figure_style.py` | 그림 스크립트가 공유하는 한글 글꼴 설정 |

### 실험 스크립트

| 파일 | 역할 |
|---|---|
| `01_generate_H.py` | 2차원 라우터·디바이스 위치와 거리 기반 채널 이득 행렬 생성 |
| `02_fullsearch_power.py` | 완전탐색으로 최적 전력 라벨 생성 (벡터화) |
| `fullsearch_power.m` | 같은 라벨을 만드는 MATLAB 완전탐색 |
| `03_train_dnn.py` | 지도 DNN 학습 (라우터별 후보 분류) |
| `04_train_unsupervised_dnn.py` | 비지도 DNN 학습 (합용량 직접 최대화) |
| `05_train_dqn.py` | 1단계 DQN 학습 (전력 벡터 하나 = 행동 하나) |
| `05b_train_branching_dqn.py` | 라우터별 Q-head를 둔 DQN. 출력이 `5^K` 대신 `K x 5` |
| `06_compare_methods.py` | 완전탐색, DNN 2종, DQN 3종, 순차 그리디, best-of-100, random, all-max 요약 |
| `07_ber_simulation.py` | 방법별 전력 벡터에 대한 BPSK 비트 오류율 시뮬레이션 |
| `08_shannon_throughput.py` | 방법별 전력 벡터에 대한 이상적 부호의 Shannon 처리량 |
| `09_generate_figures.py` | Matplotlib으로 그림 생성 |
| `10_export_dashboard_data.py` | 검증된 결과 파일을 정적 대시보드로 내보내기 |
| `11_energy_analysis.py` | 방법별 송신 전력 비용과 에너지 효율 비교 |
| `12_scalability_benchmark.py` | `K`가 커질 때 완전탐색과 DNN의 결정 시간 측정 |
| `13_topn_decoding.py` | 상위 N개 재평가로, 각 방법이 독립 argmax에서 잃는 양 측정 |
| `14_constant_sensitivity.py` | 실험 상수가 결과를 실제로 얼마나 바꾸는지 측정 |
| `15_batch_size_comparison.py` | 지도 DNN의 batch size 비교. 모든 방법을 128로 통일한 근거 |
| `16_interference_sweep.py` | 디바이스–라우터 페어링 반경별로 재생성·재라벨·재학습해 디코딩 손실과 간섭의 관계 측정 |
| `17_generate_variable_k.py` | 라우터 수별 데이터셋 생성. `--full-label-max-k` 위에서는 테스트만 라벨링 |
| `18_train_gnn.py` | 여러 라우터 수로 GNN을 학습하고, 학습에 없던 수에서 두 디코딩으로 평가 |
| `19_extrapolation.py` | 학습 범위를 한참 넘는 K = 12, 15, 20에서 GNN을 국소 탐색과 비교. `--top-n`으로 디코딩 예산 조절 |
| `20_distribution_shift.py` | 페어링 반경을 바꿔, 본 적 없는 간섭 조건에서 GNN 평가 |
| `21_export_web_model.py` | 모델 구조·정규화 스칼라·PyTorch 테스트 벡터를 `web/model.json`에, float32 가중치를 `web/model.weights.bin`에 기록 |
| `22_gnn_seed_summary.py` | 단일 seed GNN 실행 여러 개를 라우터 수별 평균/표준편차 표로 집계 |
| `23_objective_comparison.py` | 목적함수별 최적해를 완전탐색으로 구해, 켜지는 라우터 수 비교 |
| `24_relabel_fair.py` | 기존 채널을 비례공정 최적해로 다시 라벨링 |
| `25_case_studies.py` | K = 6 사례 카탈로그. 최악 배치를 포함해 방법별 전력 벡터, 라우터별 SINR·용량 기록 |
| `26_placement_robustness.py` | 라우터 배치 패턴 5종에서 GNN과 고전 휴리스틱 평가 |
| `27_unsupervised_rounding.py` | 비지도 DNN의 디코딩 비교(argmax, 기댓값 반올림, 상위 N개, 표본) |
| `28_seed_tables.py` | seed별 간섭 스윕·배치 강건성 실행을 평균 ± 표준편차 표로 집계 |
| `run_server_experiments.py` | 서버에서 단일/다중 seed 학습을 격리해 실행 |
| `validate_experiment.py` | 채널 데이터, 라벨, 체크포인트, 용량, 결과 메타데이터 교차 검증 |
| `visualize_network.m` | MATLAB 그림 생성 (선택) |

### 웹

| 파일 | 역할 |
|---|---|
| `web/simulator.html`, `web/simulator.js` | 라우터와 디바이스를 끌면 모든 방법이 다시 결정하는 시뮬레이터 |
| `web/power-control.js` | 모델, 상위 N개 디코더, 채널 계산을 의존성 없이 직접 이식한 코드 |
| `web/baselines.js` | 브라우저용 완전탐색, 국소 탐색, all-max, random |
| `web/fullsearch-worker.js` | 완전탐색을 별도 스레드에서 실행 |
| `web/verify.html` | 기록된 테스트 벡터를 브라우저에서 다시 계산해 PyTorch와 같은 전력 벡터를 내는지 확인 |
| `dashboard/` | 실험 결과 정적 대시보드 |

### 폴더

| 폴더 | 내용 |
|---|---|
| `data/` | 생성된 `.dat` 파일 (H, 위치, 완전탐색 라벨) |
| `results/` | 학습·분석 스크립트의 출력 |
| `figures/` | 생성된 그림 |
| `tests/` | 통신 수식, 디코딩, 메타데이터 자동 테스트 |

## 생성 데이터 형식

`01_generate_H.py`는 다음 파일을 만듭니다.

- `data/H_train.dat`, `data/H_test.dat`
- `data/positions_train.dat`, `data/positions_test.dat`

`H_*.dat`의 각 행은 `K x K` 채널 이득 행렬 하나를 행 우선으로 펼친 것입니다
(`H11 H12 ... H1K H21 ... HKK`).

`positions_*.dat`의 각 행은 같은 샘플의 위치입니다.

```text
router_0_x router_0_y ... router_K-1_x router_K-1_y device_0_x device_0_y ... device_K-1_x device_K-1_y
```
