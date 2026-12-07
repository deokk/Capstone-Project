"""케이스 카탈로그: 특정 배치에서 특정 전력을 썼을 때 어떤 성능이 나오는가.

집계 수치("평균 99.88%")는 방법이 전반적으로 쓸 만하다는 것만 말해 준다. 그 수치가
개별 배치에서 무엇을 뜻하는지는 보여 주지 못한다. 이 스크립트는 테스트 집합에서
**기준을 정해 고른** 배치 몇 개를 골라, 배치 그림과 방법별 전력 벡터, 그리고 그
전력이 실제로 만들어 낸 라우터별 SINR과 용량을 하나로 묶는다.

케이스는 무작위로 뽑지 않는다. 무작위 표본은 평균을 다시 보여 줄 뿐이고, 알고리즘이
어디서 이기고 어디서 지는지는 **골라야** 보인다. 잘한 배치만 고르면 자료가 아니라
광고가 되므로 최악 배치를 반드시 포함한다.

K=6에서만 만든다. 완전탐색 최적해가 있어야 "이 전력이 최적 대비 몇 %"라고 말할 수
있고, 그 보장이 있는 구간이 K<=8이기 때문이다.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import figure_style
from artifact_metadata import write_metadata
from decoding import DEFAULT_TOP_N, decode_checkpoint
from heuristics import best_of_n_random, greedy_activation
from experiment_config import RANDOM_SEED, DATA_DIR, K, NOISE_POWER, RESULTS_DIR
from fairness import link_capacities


OUTPUT_DIR = RESULTS_DIR / "case_studies"

# 06_compare_methods.py와 같은 정의를 쓴다. 이름, 결과 파일, 전력 열, 체크포인트, joint 여부.
LEARNED_METHODS = [
    ("Supervised DNN", "dnn_result.dat", (4, 10), "trained_model.pt", False),
    ("Unsupervised DNN", "unsupervised_result.dat", (12, 18), "unsupervised_model.pt", False),
    ("DQN", "dqn_result.dat", (5, 11), "dqn_model.pt", True),
]

# 1 bit/s/Hz 이상 받는 링크를 "서비스된다"고 본다. 켜진 것과 서비스되는 것은 다르다.
USEFUL_BITS = 1.0
ON_THRESHOLD = 1e-9
# best-of-N 무작위 기준선의 시도 횟수. 26_placement_robustness.py와 같다.
RANDOM_TRIES = 100


def load_inputs():
    """채널, 좌표, 완전탐색 최적해, 그리고 방법별 argmax/상위 N개 전력."""
    H_flat = np.loadtxt(DATA_DIR / "H_test.dat")
    positions = np.loadtxt(DATA_DIR / "positions_test.dat")
    labels = np.loadtxt(DATA_DIR / "label_test.dat")
    H = H_flat.reshape(-1, K, K)

    methods = {}
    for name, result_file, (start, stop), checkpoint, joint_head in LEARNED_METHODS:
        stored = np.loadtxt(RESULTS_DIR / result_file)[:, start:stop]
        argmax = decode_checkpoint(RESULTS_DIR / checkpoint, H, joint_head, 1)
        if not np.allclose(argmax, stored, atol=1e-8):
            raise SystemExit(
                f"{name}: 체크포인트를 top_n=1로 디코딩한 결과가 {result_file}의 "
                "저장된 전력과 다릅니다. 둘 중 하나가 낡았습니다."
            )
        methods[name] = {
            "argmax": argmax,
            "topn": decode_checkpoint(RESULTS_DIR / checkpoint, H, joint_head, DEFAULT_TOP_N),
        }
    return H, positions, labels, methods


def link_sir_db(H):
    """링크마다 '내 신호 대 남의 신호' 비. 전력을 빼고 본 그 배치의 난이도다."""
    desired = np.diag(H)
    interference = H.sum(axis=1) - desired
    return 10.0 * np.log10(desired / interference)


def evaluate(H_one, powers):
    capacities = link_capacities(H_one, np.asarray(powers)[np.newaxis, :], NOISE_POWER)[0]
    sinr = 2.0 ** capacities - 1.0
    return capacities, sinr


def active_set(powers):
    return tuple(index + 1 for index in range(len(powers)) if powers[index] > ON_THRESHOLD)


def observations(optimum_powers, method_powers, capacities, H_one):
    """케이스에서 **계산으로 확인되는** 사실만 문장으로 만든다.

    해석을 지어내지 않기 위해, 여기서 나오는 문장은 전부 위 수치에서 바로 따라오는
    것들이다.
    """
    notes = []
    optimum_on = active_set(optimum_powers)
    same_on = all(active_set(p) == optimum_on for p in method_powers.values())
    if same_on:
        notes.append(
            f"네 방법이 켠 라우터 집합이 {{{', '.join(map(str, optimum_on))}}}로 모두 같다. "
            "차이는 링크 선택이 아니라 전력 레벨 선택에서만 나온다."
        )
    else:
        wanted = "{" + ", ".join(map(str, optimum_on)) + "}"
        for name, powers in method_powers.items():
            chosen = active_set(powers)
            if chosen == optimum_on:
                continue
            if not chosen:
                # 전부 끄는 예측은 그냥 '다른 선택'이 아니라 서비스가 0이 되는 고장이다.
                notes.append(
                    f"{name}은 **라우터를 하나도 켜지 않았다**. 최적해 {wanted}와 다를 뿐 "
                    "아니라 합용량이 0이 되어 아무도 서비스받지 못한다. "
                    "라우터별로 독립 판단하면 서로 '내가 끄는 편이 낫다'고 몰릴 수 있다."
                )
            else:
                notes.append(
                    f"{name}은 {{{', '.join(map(str, chosen))}}}를 켜서 최적해 {wanted}와 "
                    "링크 선택부터 다르다."
                )

    off = [k for k in range(K) if optimum_powers[k] <= ON_THRESHOLD]
    if off:
        sir = link_sir_db(H_one)
        worst = min(off, key=lambda k: sir[k])
        notes.append(
            f"최적해가 끈 라우터 중 {worst + 1}번은 링크 SIR이 {sir[worst]:+.1f} dB다. "
            "자기 기기보다 남의 라우터가 더 세게 닿는 자리라, 켜면 자기 몫보다 "
            "남에게 주는 간섭이 더 크다."
        )

    useful = {name: int((c >= USEFUL_BITS).sum()) for name, c in capacities.items()}
    best_name = max(useful, key=lambda n: (useful[n], -len(n)))
    if useful[best_name] != useful["Full-search"]:
        notes.append(
            f"쓸 만한 속도({USEFUL_BITS} bit/s/Hz 이상)를 받는 링크 수가 "
            f"최적해 {useful['Full-search']}개 대비 방법별로 달라진다: "
            + ", ".join(f"{n} {useful[n]}개" for n in useful if n != "Full-search") + "."
        )
    return notes


def build_case(index, H, positions, labels, methods, title, reason):
    H_one = H[index]
    optimum_powers = labels[index, 1:]

    vectors = {"Full-search": optimum_powers}
    for name in methods:
        vectors[f"{name} (argmax)"] = methods[name]["argmax"][index]
        vectors[f"{name} (상위 {DEFAULT_TOP_N}개)"] = methods[name]["topn"][index]
    # 학습 없는 고전 기준선. 학습 모델이 이들보다 못한 배치가 있다면 그것도 결과다.
    vectors["순차 그리디"], _ = greedy_activation(H_one)
    vectors[f"best-of-{RANDOM_TRIES}"], _ = best_of_n_random(
        H_one, tries=RANDOM_TRIES, rng=np.random.default_rng(RANDOM_SEED + index))

    rows, capacities = [], {}
    optimum_total = None
    for name, powers in vectors.items():
        caps, sinr = evaluate(H_one, powers)
        total = float(caps.sum())
        optimum_total = optimum_total or total
        capacities[name] = caps
        rows.append({
            "method": name,
            "powers": [float(p) for p in powers],
            "active": list(active_set(powers)),
            "sum_capacity": total,
            "ratio": total / optimum_total,
            "link_capacity": [float(c) for c in caps],
            "link_sinr_db": [float(10 * np.log10(s)) if s > 0 else None for s in sinr],
            "weakest": float(caps[caps > 0].min()) if np.any(caps > 0) else 0.0,
            "useful": int((caps >= USEFUL_BITS).sum()),
        })

    argmax_only = {name: methods[name]["argmax"][index] for name in methods}
    return {
        "sample": index + 1,
        "title": title,
        "reason": reason,
        "routers": positions[index, : 2 * K].reshape(K, 2).tolist(),
        "devices": positions[index, 2 * K :].reshape(K, 2).tolist(),
        "link_sir_db": [float(v) for v in link_sir_db(H_one)],
        "rows": rows,
        "notes": observations(optimum_powers, argmax_only,
                              {"Full-search": capacities["Full-search"],
                               **{n: capacities[f"{n} (argmax)"] for n in methods}},
                              H_one),
    }


def select_indices(labels, methods, H):
    """기준을 정해 케이스를 고른다. 각 기준이 무엇을 보여 주려는지 함께 적는다."""
    optimum = labels[:, 0]
    reference = methods["Supervised DNN"]
    argmax_ratio = np.array([
        link_capacities(H[i], reference["argmax"][i][np.newaxis, :], NOISE_POWER)[0].sum()
        for i in range(len(H))
    ]) / optimum
    topn_ratio = np.array([
        link_capacities(H[i], reference["topn"][i][np.newaxis, :], NOISE_POWER)[0].sum()
        for i in range(len(H))
    ]) / optimum
    optimum_active = (labels[:, 1:] > ON_THRESHOLD).sum(axis=1)

    # 기준마다 **순위**를 준다. 여러 기준이 같은 배치를 가리키는 일이 흔하고
    # (최악 배치가 보통 상위 N개가 가장 크게 되살리는 배치이기도 하다), 같은
    # 케이스를 세 번 싣는 카탈로그는 쓸모가 없다. 앞 기준이 가져간 배치는
    # 다음 기준이 건너뛴다.
    criteria = [
        (np.argsort(np.abs(argmax_ratio - np.median(argmax_ratio))),
         "전형적인 배치",
         "argmax 성능이 테스트 집합의 중앙값에 가장 가까운 배치. 평소 동작이다."),
        (np.argsort(-argmax_ratio),
         "최적해를 그대로 찾은 배치",
         "추가 탐색 없이 라우터별 argmax만으로 완전탐색 최적해와 같은 전력이 나왔다."),
        (np.argsort(argmax_ratio),
         "가장 크게 잃은 배치",
         "argmax 성능이 테스트 집합에서 최저인 배치. 한계를 숨기지 않기 위해 넣는다."),
        (np.argsort(-(topn_ratio - argmax_ratio)),
         "상위 N개 디코딩이 되살린 배치",
         "라우터별 argmax로는 크게 잃는데 상위 N개를 실제 합용량으로 재채점하면 "
         "회복되는 배치. 이 프로젝트의 핵심 주장을 한 장으로 보여 준다."),
        (np.lexsort((-argmax_ratio, optimum_active)),
         "대부분 꺼야 하는 배치",
         "완전탐색 최적해가 가장 적은 라우터만 켜는 배치. 끄는 것이 알고리즘의 "
         "결함이 아니라 그 지형의 정답임을 보여 준다."),
        (np.lexsort((-argmax_ratio, -optimum_active)),
         "대부분 켤 수 있는 배치",
         "완전탐색 최적해가 가장 많은 라우터를 켜는 배치. 간섭이 약하면 같은 "
         "방법이 전혀 다른 답을 낸다."),
    ]

    chosen, taken = [], set()
    for order, title, reason in criteria:
        for index in order:
            if int(index) not in taken:
                taken.add(int(index))
                chosen.append((int(index), title, reason))
                break
    return chosen


def draw_case(case, path):
    import matplotlib.pyplot as plt

    figure_style.use_korean_font()
    routers = np.array(case["routers"])
    devices = np.array(case["devices"])
    optimum = case["rows"][0]
    palette = plt.get_cmap("tab10")

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2))

    for k in range(K):
        colour = palette(k % 10)
        power = optimum["powers"][k]
        on = power > ON_THRESHOLD
        left.plot([routers[k, 0], devices[k, 0]], [routers[k, 1], devices[k, 1]],
                  color=colour if on else "#c3cfe0",
                  linewidth=1.0 + 4.0 * power, alpha=0.95 if on else 0.6,
                  zorder=2, linestyle="-" if on else "--")
        left.scatter(*routers[k], marker="s", s=130, color=colour if on else "#c3cfe0",
                     edgecolor="white", linewidth=1.4, zorder=3)
        left.scatter(*devices[k], marker="o", s=110, facecolor="white",
                     edgecolor=colour if on else "#c3cfe0", linewidth=2.2, zorder=3)
        left.annotate(f"{k + 1}", routers[k], textcoords="offset points",
                      xytext=(9, 7), fontsize=10, fontweight="bold")
    left.set_title(f"샘플 {case['sample']} — 완전탐색 최적 전력 배분", fontsize=12)
    left.set_xlabel("m")
    left.set_ylabel("m")
    left.set_aspect("equal")
    left.grid(alpha=0.25)

    shown = [row for row in case["rows"]
             if "argmax" not in row["method"] or "Supervised" in row["method"]]
    width = 0.8 / len(shown)
    offsets = (np.arange(len(shown)) - (len(shown) - 1) / 2) * width
    for position, row in zip(offsets, shown):
        right.bar(np.arange(K) + position, row["link_capacity"], width=width,
                  label=f"{row['method']} ({row['ratio']:.1%})")
    right.set_xticks(np.arange(K))
    right.set_xticklabels([f"{k + 1}\n{case['link_sir_db'][k]:+.0f}dB" for k in range(K)])
    right.set_xlabel("라우터 (아래는 링크 SIR)")
    right.set_ylabel("용량 [bit/s/Hz]")
    right.set_title("라우터별 용량", fontsize=12)
    right.legend(fontsize=8)
    right.grid(axis="y", alpha=0.25)

    figure.suptitle(case["title"], fontsize=14, fontweight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def format_powers(powers):
    return " ".join("off" if p <= ON_THRESHOLD else f"{p:.2f}" for p in powers)


def write_markdown(cases, path, figure_names):
    lines = [
        "# 케이스 카탈로그",
        "",
        f"테스트 집합(K = {K}, 2,000개 배치)에서 기준을 정해 고른 {len(cases)}개 배치다. "
        "각 배치마다 **어떤 전력을 썼을 때 어떤 성능이 나왔는지**를 적는다.",
        "",
        "비율은 모두 **완전탐색 최적해 대비**다. K <= 8에서는 전력 벡터를 전부 세어 "
        "최적해를 보장할 수 있으므로, 여기 적힌 비율은 추정이 아니라 사실이다.",
        "",
        f"'쓸 만한 링크'는 {USEFUL_BITS} bit/s/Hz 이상 받는 링크 수다. 켜져 있는 것과 "
        "서비스되는 것은 다르므로 따로 센다.",
        "",
    ]
    for case, figure_name in zip(cases, figure_names):
        lines += [
            f"## {case['title']} (샘플 {case['sample']})",
            "",
            f"*{case['reason']}*",
            "",
            f"![{case['title']}]({figure_name})",
            "",
            "| 링크 | " + " | ".join(str(k + 1) for k in range(K)) + " |",
            "|---|" + "---:|" * K,
            "| 링크 SIR | " + " | ".join(f"{v:+.1f} dB" for v in case["link_sir_db"]) + " |",
            "",
            "| 방법 | 전력 벡터 | 켠 라우터 | 합용량 | 최적 대비 | 최약 활성 링크 | 쓸 만한 링크 |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
        for row in case["rows"]:
            lines.append(
                f"| {row['method']} | `{format_powers(row['powers'])}` | "
                f"{len(row['active'])}개 | {row['sum_capacity']:.3f} | "
                f"{row['ratio']:.2%} | {row['weakest']:.3f} | {row['useful']}개 |"
            )
        lines.append("")
        if case["notes"]:
            lines.append("**이 배치에서 확인되는 것**")
            lines.append("")
            lines += [f"- {note}" for note in case["notes"]]
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # 케이스 선정이 바뀌면 파일 이름도 바뀐다. 지난 실행의 그림이 남아 있으면
    # 카탈로그에 없는 배치가 폴더에 섞인다.
    for stale in args.output_dir.glob("case_*.png"):
        stale.unlink()

    H, positions, labels, methods = load_inputs()
    selections = select_indices(labels, methods, H)

    cases, figure_names = [], []
    for index, title, reason in selections:
        case = build_case(index, H, positions, labels, methods, title, reason)
        name = f"case_{case['sample']:04d}.png"
        draw_case(case, args.output_dir / name)
        cases.append(case)
        figure_names.append(name)
        print(f"샘플 {case['sample']:4d}  {title}")
        for row in case["rows"]:
            print(f"    {row['method']:<26} {format_powers(row['powers']):<28} "
                  f"{row['sum_capacity']:>7.3f}  {row['ratio']:>7.2%}")

    write_markdown(cases, args.output_dir / "cases.md", figure_names)
    (args.output_dir / "cases.json").write_text(
        json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    write_metadata(args.output_dir / "case_studies_metadata.json", "case_studies",
                   {"samples": [c["sample"] for c in cases], "top_n": DEFAULT_TOP_N})
    print(f"\nSaved {args.output_dir / 'cases.md'}")


if __name__ == "__main__":
    main()
