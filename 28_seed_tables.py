"""단일 seed로 기록돼 있던 두 표를 3-seed 평균 ± 표준편차로 바꾼다.

- 간섭 스윕 (9.13절): `16_interference_sweep.py --seed <s>`가 남긴 지점별 CSV를 모은다.
  seed 42는 `results/interference_sweep.csv`, 나머지는
  `results/interference_sweep_seeds/seed<s>/interference_sweep.csv`에 있다.
  채널과 라벨은 seed 간에 공유했으므로 표준편차는 순수하게 학습 변동이다.
- 배치 분포 (9.31절): `26_placement_robustness.py`를 GNN seed 42/123/2026 체크포인트로
  각각 돌린 CSV를 모은다. 배치 표본은 고정했으므로 역시 모델 변동만 잰다.

두 표 모두 seed별 값이 완전히 같으면 seed가 학습에 반영되지 않은 것이므로 멈춘다.
"""

import argparse
import csv
import statistics
from pathlib import Path

from experiment_config import RESULTS_DIR

SWEEP_SEED_DIR = RESULTS_DIR / "interference_sweep_seeds"
PLACEMENT_SEED_DIR = RESULTS_DIR / "placement_robustness_seeds"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def aggregate(runs, key_columns, metric_columns):
    """runs: seed -> rows. 같은 키의 행끼리 평균과 표준편차를 낸다."""
    grouped = {}
    for seed, rows in runs.items():
        for row in rows:
            key = tuple(row[c] for c in key_columns)
            grouped.setdefault(key, {})[seed] = row

    seeds = sorted(runs)
    identical = []
    for key, by_seed in grouped.items():
        if sorted(by_seed) != seeds:
            raise SystemExit(f"{key}: seed {sorted(by_seed)}만 있습니다. 전부 {seeds}여야 합니다.")
        values = [tuple(by_seed[s][c] for c in metric_columns) for s in seeds]
        identical.append(len(set(values)) == 1)
    # 학습 없는 기준선(그리디, 전부 최대)은 seed와 무관하므로 행마다 같은 것이 정상이다.
    # 표 전체가 같을 때만 seed가 학습에 반영되지 않은 것이다.
    if len(seeds) > 1 and all(identical):
        raise SystemExit("모든 seed의 값이 같습니다. seed가 학습에 반영되지 않았습니다.")

    out = []
    for key, by_seed in grouped.items():
        row = dict(zip(key_columns, key))
        row["seeds"] = len(seeds)
        for column in metric_columns:
            numbers = [float(by_seed[s][column]) for s in seeds if by_seed[s][column] != ""]
            if not numbers:
                row[f"{column}_mean"], row[f"{column}_std"] = "", ""
                continue
            row[f"{column}_mean"] = statistics.mean(numbers)
            row[f"{column}_std"] = statistics.stdev(numbers) if len(numbers) > 1 else 0.0
        out.append(row)
    return out


def interference_sweep():
    runs = {42: read_csv(RESULTS_DIR / "interference_sweep.csv")}
    for directory in sorted(SWEEP_SEED_DIR.glob("seed*")):
        path = directory / "interference_sweep.csv"
        if path.exists():
            runs[int(directory.name[4:])] = read_csv(path)
    metrics = ["argmax_ratio", "topn_ratio", "soft_ratio", "decoding_gain_pp", "rounding_loss_pp"]
    rows = aggregate(runs, ["pairing_radius", "method"], metrics)
    for row in rows:  # 채널 통계는 seed 간 공유라 한 번만 붙인다.
        source = next(r for r in runs[42] if r["pairing_radius"] == row["pairing_radius"])
        row["median_link_sir_db"] = float(source["median_link_sir_db"])
        row["optimal_active_routers"] = float(source["optimal_active_routers"])

    print(f"\n간섭 스윕, seed {sorted(runs)}")
    print(f"{'반경':<9}{'SIR':>8}  {'방법':<18}{'argmax':>18}{'상위 10개':>18}{'결합 선택 손실':>16}{'반올림 손실':>14}")
    for row in rows:
        label = "제약 없음" if row["pairing_radius"] == "" else f"{float(row['pairing_radius']):g} m"
        rounding = ("" if row["rounding_loss_pp_mean"] == ""
                    else f"{row['rounding_loss_pp_mean']:+.2f}±{row['rounding_loss_pp_std']:.2f}")
        print(f"{label:<9}{row['median_link_sir_db']:>+7.1f}dB {row['method']:<18}"
              f"{row['argmax_ratio_mean']:>9.2%} ±{row['argmax_ratio_std']:.2%} "
              f"{row['topn_ratio_mean']:>9.2%} ±{row['topn_ratio_std']:.2%} "
              f"{row['decoding_gain_pp_mean']:>+9.2f}±{row['decoding_gain_pp_std']:.2f}  {rounding:>12}")
    write_csv(RESULTS_DIR / "interference_sweep_3seed.csv", rows)


def placement():
    runs = {}
    for path in sorted(PLACEMENT_SEED_DIR.glob("seed*.csv")):
        runs[int(path.stem[4:])] = read_csv(path)
    if not runs:
        print("배치 분포 seed 파일이 없습니다. 건너뜀.")
        return
    rows = aggregate(runs, ["distribution", "method"], ["ratio", "worst_ratio", "active"])
    first = next(iter(runs.values()))
    for row in rows:
        source = next(r for r in first if r["distribution"] == row["distribution"])
        row["median_link_sir_db"] = float(source["median_link_sir_db"])
        row["optimum_active"] = float(source["optimum_active"])

    print(f"\n배치 분포, GNN seed {sorted(runs)}")
    print(f"{'분포':<11}{'방법':<16}{'평균 비율':>20}{'최악 비율':>20}")
    for row in rows:
        print(f"{row['distribution']:<11}{row['method']:<16}"
              f"{row['ratio_mean']:>10.2%} ±{row['ratio_std']:.2%} "
              f"{row['worst_ratio_mean']:>10.2%} ±{row['worst_ratio_std']:.2%}")
    write_csv(RESULTS_DIR / "placement_robustness_3seed.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    interference_sweep()
    placement()


if __name__ == "__main__":
    main()
