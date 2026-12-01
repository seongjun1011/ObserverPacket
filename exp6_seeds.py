"""
실험 6: 최종 파이프라인(train_v2.py)의 seed 반복 - 보고하는 수치가 '운 좋은 한 번'이 아닌지 확인

같은 데이터 분할(cache/v2_split.npz)에서 seed 만 바꿔 5번 학습·평가
  seed 가 바꾸는 것: RF 의 부트스트랩 표본·분기 후보 피처 선택, kNN 정상 기준 표본 5,000개 추출
  고정된 것     : 학습/검증/테스트 분할, 임계값 규칙(0.5 / 0.6 / 검증 정상 99.95 백분위)
결과는 평균 ± 표준편차(표본 표준편차, n=5)와 최소~최대로 보고

실행: python exp6_seeds.py
산출: results_v2/exp6_seeds.csv (seed 별), results_v2/exp6_seeds.json (요약 + 공격별 탐지율)
"""
import time

import numpy as np
import pandas as pd

import v2lib as V
from train_v2 import evaluate, fit_pipeline

SEEDS = [42, 0, 1, 2, 3]


def main():
    t0 = time.time()
    d = V.load()
    ytr, yva = V.to_class(d["y_tr"]), V.to_class(d["y_va"])
    rows, per_label = [], {}
    for s in SEEDS:
        ts = time.time()
        rf, sc, R, knn_th, _ = fit_pipeline(d, ytr, yva, seed=s)
        _, cnt_te, summ = evaluate(rf, sc, R, knn_th, d["X_te"], d["y_te"])
        _, cnt_un, _ = evaluate(rf, sc, R, knn_th, d["X_un"], d["y_un"])
        row = {"seed": s, "knn_threshold": knn_th, **summ,
               "benign_block_n": cnt_te[V.BENIGN]["BLOCK"]}
        for l, c in {**cnt_te, **cnt_un}.items():
            if l == V.BENIGN:
                continue
            n = sum(c.values())
            per_label.setdefault(l, []).append(1 - c["ALLOW"] / n)    # 무엇이든 조치(경보·차단·미지 의심)한 비율
            if l in V.UNSEEN:
                row[f"{l}_review"] = c["REVIEW"]
                row[f"{l}_flagged"] = n - c["ALLOW"]
        rows.append(row)
        print(f"seed {s:>2}: 탐지 {summ['detection_rate_any']*100:.2f}%  정상 차단후보 {summ['benign_block_rate']*100:.4f}%"
              f"  정상 미지의심 {summ['benign_review_rate']*100:.3f}%  Heartbleed {row['Heartbleed_flagged']}/11"
              f"  Infiltration {row['Infiltration_flagged']}/36  ({time.time() - ts:.0f}초)")

    df = pd.DataFrame(rows)
    df.to_csv("results_v2/exp6_seeds.csv", index=False)
    stat = lambda v: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)), "min": float(np.min(v)),
                      "max": float(np.max(v))}
    summary = {k: stat(df[k]) for k in df.columns if k != "seed"}
    out = {"seeds": SEEDS, "summary": summary, "per_label_flagged_rate": {l: stat(v) for l, v in per_label.items()},
           "note": "분할 고정, seed 는 RF 무작위성·kNN 기준 표본만 바꿈. std 는 표본 표준편차(n=5)"}
    V.save_json(out, "results_v2/exp6_seeds.json")

    print("\n요약 (평균 ± 표준편차, 최소~최대)")
    for k in ["detection_rate_any", "detection_rate_alert_or_block", "benign_block_rate",
              "benign_alert_or_block_rate", "benign_review_rate"]:
        s = summary[k]
        print(f"  {k:<32} {s['mean']*100:7.3f} ± {s['std']*100:.3f}%  ({s['min']*100:.3f} ~ {s['max']*100:.3f})")
    print("\n공격별 조치율 (평균 ± 표준편차)")
    for l, v in sorted(out["per_label_flagged_rate"].items(), key=lambda kv: -kv[1]["mean"]):
        print(f"  {l:<28} {v['mean']*100:6.2f} ± {v['std']*100:.2f}%")
    print(f"\n({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
