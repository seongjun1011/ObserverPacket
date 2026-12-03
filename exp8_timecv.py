"""
실험 8 - 테스트를 보지 않는 모델 선택 (학습 구간 안의 시간 순서 교차 검증)

배경: 실험 5 에서 RF 50/10 을 고른 근거에 '테스트 시기 오탐'이 들어가 있었음 -> 테스트를 보고 고른 것과 같다는 약점.
방법: 학습 구간을 원본 라벨별 기록 순서로 4등분 -> 앞부분으로 학습하고 바로 다음 부분으로 평가하는 것을 3번, 마지막으로 학습 전체 -> 검증 구간
      (모두 '과거로 학습해 미래를 판정'). 테스트 구간은 쓰지 않음
선택 규칙(미리 정함): 공격 확률 0.6(차단 기준)에서 '네 번 중 가장 나쁜 오탐률'이 가장 낮은 모델. 탐지율은 함께 보고
라벨 오류 의심 정상(실험 5·train_v2 와 같은 기준: RF 50/10 이 PortScan 확률 0.99 이상)은 검증 구간에서만 제외
결과: results_v2/exp8_timecv.json / .csv
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import v2lib as V

PARTS = 4


def models():
    rf = lambda n, depth: RandomForestClassifier(n_estimators=n, max_depth=depth, n_jobs=-1, random_state=42)
    gb = lambda w, **kw: lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                                            subsample_freq=1, colsample_bytree=0.8, class_weight=w, random_state=42, n_jobs=-1, verbose=-1, **kw)
    # 다중 클래스 부스팅은 희귀 클래스에서 잎 값이 폭주해 발산할 수 있음 -> 한 번에 움직이는 크기(max_delta_step)와 L2 규제로 안정화한 설정도 비교
    stable = dict(max_delta_step=1.0, reg_lambda=10.0, min_child_weight=1.0)
    return {"RF 50/10": rf(50, 10), "RF 100/20": rf(100, 20), "LightGBM": gb(None), "LightGBM 균형": gb("balanced"),
            "LightGBM 안정화": gb(None, **stable), "LightGBM 균형·안정화": gb("balanced", **stable)}


def time_part(y, parts=PARTS):
    """원본 라벨마다 기록 순서로 parts 등분한 번호 (0 = 가장 앞)"""
    out = np.zeros(len(y), int)
    for l in pd.unique(y):
        i = np.where(y == l)[0]
        out[i] = np.arange(len(i)) * parts // len(i)
    return out


def p_attack(m, X):
    return 1 - m.predict_proba(X)[:, list(m.classes_).index(V.BENIGN)]


def main():
    t0 = time.time()
    d = V.load()
    ytr, yva = V.to_class(d["y_tr"]).astype(str), V.to_class(d["y_va"]).astype(str)
    part = time_part(d["y_tr"])
    ref = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42).fit(d["X_tr"], ytr)
    noisy = (yva == V.BENIGN) & (ref.predict_proba(d["X_va"])[:, list(ref.classes_).index("PortScan")] >= 0.99)
    folds = [(f"1~{k}/4 -> {k + 1}/4", d["X_tr"][part < k], ytr[part < k], d["X_tr"][part == k], ytr[part == k]) for k in range(1, PARTS)]
    folds.append(("학습 전체 -> 검증", d["X_tr"], ytr, d["X_va"][~noisy], yva[~noisy]))
    rows = []
    for name in models():
        for fold, Xa, ya, Xb, yb in folds:
            p = p_attack(models()[name].fit(Xa, ya), Xb)
            atk = yb != V.BENIGN
            r = {"model": name, "fold": fold}
            for t in (0.5, 0.6):
                r[f"dr_{t}"], r[f"fpr_{t}"] = float((p[atk] >= t).mean()), float((p[~atk] >= t).mean())
            rows.append(r)
            print(name, fold, {k: f"{v*100:.3f}" for k, v in r.items() if k[:2] in ("dr", "fp")}, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results_v2/exp8_timecv.csv", index=False, encoding="utf-8-sig")
    g = df.groupby("model", sort=False)
    s = pd.DataFrame({"dr_mean": g["dr_0.6"].mean(), "dr_min": g["dr_0.6"].min(), "fpr_mean": g["fpr_0.6"].mean(), "fpr_worst": g["fpr_0.6"].max(),
                      "fpr_worst_0.5": g["fpr_0.5"].max(), "dr_mean_0.5": g["dr_0.5"].mean()})
    print((s * 100).round(3).to_string(), "\n선택:", s["fpr_worst"].idxmin(), f"({time.time() - t0:.0f}초)")
    V.save_json({"rule": "차단 기준 0.6 의 최악 오탐률 최소", "selected": s["fpr_worst"].idxmin(), "summary": s.to_dict("index"),
                 "noisy_val_excluded": int(noisy.sum()), "folds": rows}, "results_v2/exp8_timecv.json")


if __name__ == "__main__":
    main()
