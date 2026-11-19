"""
시드 반복 실험 집계: 같은 설정을 시드만 바꿔 여러 번 학습한 결과(metrics.json)를 모아 평균 ± 표준편차를 냅니다.
시드가 바꾸는 것: 클래스당 상한 표본 추출, (random 분할이면) 학습/테스트 분할, 모델 초기값·트리 무작위성.
"모델 간 차이가 우연이 아닌가?"에 답하기 위한 실험입니다.

실행 예 (먼저 train.py 를 시드별로 실행):
  python train.py --data data/cic_ids2017_merged.csv --max-per-class 50000 --split block --seed 7 \
         --results-dir runs/block_s7 --models-dir runs/block_s7/models
  python seed_summary.py
결과: results_seeds.csv
"""
import csv
import json
import os

import numpy as np

RUNS = {  # 분할 -> 시드별 metrics.json 경로 (시드 42 는 기본 실행 결과 폴더)
    "block": {42: "results_block", 7: "runs/block_s7", 123: "runs/block_s123"},
    "random": {42: "results", 7: "runs/random_s7", 123: "runs/random_s123"},
    # 서버용 경량 RF (50그루, 깊이 10) 설정의 블록 분할 반복
    "block_rf50": {42: "results_block_rf50", 7: "runs/block_rf50_s7", 123: "runs/block_rf50_s123"},
}


def load(path):
    with open(os.path.join(path, "metrics.json"), encoding="utf-8") as f:
        return json.load(f)


def main():
    out = []
    for split, seeds in RUNS.items():
        ms = {s: load(p) for s, p in seeds.items() if os.path.exists(os.path.join(p, "metrics.json"))}
        if not ms:
            continue
        print(f"\n[{split}] 시드 {sorted(ms)}")
        first = next(iter(ms.values()))
        for model in first["classification"]:
            f1 = np.array([m["classification"][model]["macro_f1"] for m in ms.values()]) * 100
            acc = np.array([m["classification"][model]["accuracy"] for m in ms.values()]) * 100
            out.append([split, "분류", model, len(f1), "Macro F1", f"{f1.mean():.2f}", f"{f1.std(ddof=1) if len(f1) > 1 else 0:.2f}",
                        f"{f1.min():.2f}", f"{f1.max():.2f}"])
            out.append([split, "분류", model, len(acc), "정확도", f"{acc.mean():.2f}", f"{acc.std(ddof=1) if len(acc) > 1 else 0:.2f}",
                        f"{acc.min():.2f}", f"{acc.max():.2f}"])
            print(f"  {model:<20s} Macro F1 {f1.mean():.2f} ± {f1.std(ddof=1) if len(f1) > 1 else 0:.2f}%  (최소 {f1.min():.2f}, 최대 {f1.max():.2f})")
        for model in first["anomaly"]:
            auc = np.array([m["anomaly"][model]["roc_auc"] for m in ms.values()])
            rec = np.array([m["anomaly"][model]["recall"] for m in ms.values()]) * 100
            out.append([split, "이상 탐지", model, len(auc), "ROC-AUC", f"{auc.mean():.4f}", f"{auc.std(ddof=1) if len(auc) > 1 else 0:.4f}",
                        f"{auc.min():.4f}", f"{auc.max():.4f}"])
            out.append([split, "이상 탐지", model, len(rec), "공격 재현율(%)", f"{rec.mean():.2f}", f"{rec.std(ddof=1) if len(rec) > 1 else 0:.2f}",
                        f"{rec.min():.2f}", f"{rec.max():.2f}"])
            print(f"  {model:<20s} ROC-AUC {auc.mean():.4f} ± {auc.std(ddof=1) if len(auc) > 1 else 0:.4f}")
    with open("results_seeds.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["분할", "실험", "모델", "시드 수", "지표", "평균", "표준편차", "최소", "최대"])
        w.writerows(out)
    print("\n저장: results_seeds.csv")


if __name__ == "__main__":
    main()
