"""
실험 5 - 하이브리드 판정과 오탐 제어 (경보 기준 = IDS, 차단 기준 = IPS)

판정 규칙:  경보 = [분류기의 공격 확률 p_atk >= t1]  OR  [이상 점수 >= 검증 정상 q 백분위]
  - p_atk = 1 - P(BENIGN). 기본 분류기는 argmax(=p_atk 가 가장 큰 클래스)라 사실상 t1 이 고정돼 있었는데, t1 을 움직이면
    '얼마나 확신할 때 울릴지'를 직접 조절할 수 있음 (t1 을 올리면 오탐↓ 탐지↓)
  - q 를 높이면 이상 탐지가 더 '아주 이상한 것'만 울림

방법: 검증 구간에서 (t1, q) 격자를 모두 시험 -> '검증 오탐률 <= 목표'를 만족하는 조합 중 탐지율 최대를 선택
     -> 테스트와 미학습 공격(Heartbleed, Infiltration)에 그대로 적용해 한 번만 평가
목표 오탐률: 1% (IDS 경보용), 0.1% (IPS 차단용: 정상 사용자를 막으면 안 되므로 훨씬 엄격)

보정 방식 2가지
  - 고정: 탐지율·오탐률 모두 검증 구간으로 기준을 정하고 끝 (한 번 정한 기준을 계속 씀)
  - 재보정: 탐지율은 검증 구간 공격으로, 오탐률은 '테스트 시기 정상 중 시간상 맨 앞 10%'(최근 정상 트래픽)로 맞춤
           -> 평가는 그 10%를 뺀 나머지로만. 실제 관제에서 최근 트래픽으로 기준선을 주기적으로 다시 잡는 것을 흉내 냄
라벨 오류 의심 제외: 목요일 오후(침투) 구간 BENIGN 중 RF 가 PortScan 으로 확신(p>=0.99)한 플로우는
  서로 다른 포트 960개·패킷 1개·50us 로 전형적인 포트 스캔 -> 침투 후 내부 스캔 단계가 BENIGN 으로 잘못 표기된 것으로 보고
  오탐 계산에서 제외 (제외 건수는 결과에 기록)
결과: results_v2/exp5_hybrid.json / .csv
"""
import csv
import time

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import v2lib as V
from exp2_models import class_weights
from exp3_anomaly import knn_scorer, train_ae

T1 = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.01]     # 1.01 = 분류기 끔
Q = [None, 0.99, 0.995, 0.999, 0.9995, 0.9999]                         # None = 이상 탐지 끔
TARGETS = {"IDS 경보 (오탐 1%)": 0.01, "IPS 차단 (오탐 0.1%)": 0.001}


def main():
    d = V.load()
    ytr, yva, yte = V.to_class(d["y_tr"]), V.to_class(d["y_va"]), V.to_class(d["y_te"])
    cls = np.array(V.CLASSES)
    ib = list(cls).index(V.BENIGN)
    itr = np.array([list(cls).index(c) for c in ytr])
    va_atk, te_atk = yva != V.BENIGN, yte != V.BENIGN

    # 분류기 후보 3개: 공격 확률 p_atk 계산
    clf = {}
    for name, make in [
        ("RF 50/10", lambda: RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)),
        ("RF 100/20", lambda: RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)),
        ("LightGBM 균형", None),
    ]:
        t0 = time.time()
        if make is None:
            m = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.1, num_leaves=63, min_child_samples=10,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1)
            iva = np.array([list(cls).index(c) for c in yva])
            m.fit(d["X_tr"], itr, sample_weight=class_weights(itr, 1.0)[0], eval_set=[(d["X_va"], iva)],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
        else:
            m = make().fit(d["X_tr"], itr)
        col = list(m.classes_).index(ib)
        clf[name] = {s: 1 - m.predict_proba(d[f"X_{s}"])[:, col] for s in ["va", "te", "un"]}
        print(f"{name} 학습·예측 {time.time() - t0:.0f}초", flush=True)

    # 라벨 오류 의심: 검증 정상 중 기준 분류기(RF 50/10)가 PortScan 으로 확신한 플로우
    rf_ref = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42).fit(d["X_tr"], ytr)
    pr = rf_ref.predict_proba(d["X_va"])[:, list(rf_ref.classes_).index("PortScan")]
    noisy_va = (~va_atk) & (pr >= 0.99)
    print(f"라벨 오류 의심 (검증 정상 -> PortScan 확신): {noisy_va.sum():,}건 제외", flush=True)
    keep_va = ~noisy_va
    # 재보정 구간: 테스트 시기 정상 중 시간상 맨 앞 10%
    ben_idx = np.where(~te_atk)[0]
    calib = np.zeros(len(yte), bool)
    calib[ben_idx[: len(ben_idx) // 10]] = True
    eval_te = ~calib

    # 이상 탐지 후보 2개: 점수 -> 검증 정상 기준 백분위로 비교
    Xb = d["X_tr"][ytr == V.BENIGN]
    pp = V.Preproc(log=True).fit(Xb)
    ae, _ = train_ae(pp.transform(Xb), [32, 16, 8])
    sc = StandardScaler().fit(Xb.astype(np.float64))
    knn = knn_scorer(np.clip(sc.transform(Xb.astype(np.float64)), -10, 10).astype(np.float32))
    anom = {
        "AE(로그)": {s: ae(pp.transform(d[f"X_{s}"])) for s in ["va", "te", "un"]},
        "kNN": {s: knn(np.clip(sc.transform(d[f"X_{s}"].astype(np.float64)), -10, 10).astype(np.float32))
                for s in ["va", "te", "un"]},
    }

    res, rows = {}, []
    for mode in ["고정", "재보정"]:
        for cname, P in clf.items():
            for aname, A in list(anom.items()) + [("없음", None)]:
                # 오탐률을 잴 정상 집합: 고정 = 검증 정상(라벨 오류 제외), 재보정 = 테스트 시기 최근 정상 10%
                if mode == "고정":
                    fp_P, fp_A = P["va"][keep_va & ~va_atk], (A["va"][keep_va & ~va_atk] if A is not None else None)
                else:
                    fp_P, fp_A = P["te"][calib], (A["te"][calib] if A is not None else None)
                grid = []
                for t1 in T1:
                    for q in (Q if A is not None else [None]):
                        th = np.quantile(fp_A, q) if q is not None else np.inf
                        dr = (P["va"][va_atk] >= t1) | (A["va"][va_atk] > th if A is not None else False)
                        fp = (fp_P >= t1) | (fp_A > th if A is not None else False)
                        grid.append((t1, q, th, float(dr.mean()), float(fp.mean())))
                for tname, tgt in TARGETS.items():
                    ok = [g for g in grid if g[4] <= tgt]
                    t1, q, th, dr_va, fpr_cal = max(ok, key=lambda g: (g[3], -g[4]))
                    alarm_te = (P["te"] >= t1) | (A["te"] > th if A is not None else False)
                    alarm_un = (P["un"] >= t1) | (A["un"] > th if A is not None else False)
                    at, bt = alarm_te[eval_te & te_atk], alarm_te[eval_te & ~te_atk]
                    r = {"mode": mode, "t1": t1, "q": q, "val_dr": dr_va, "calib_fpr": fpr_cal,
                         "test_dr": float(at.mean()), "test_fpr": float(bt.mean()), "false_alarms": int(bt.sum()),
                         "alarm_precision": float(at.sum() / max(at.sum() + bt.sum(), 1)),
                         "unseen_dr": float(alarm_un.mean()),
                         "per_label": {l: float(alarm_te[eval_te & (d["y_te"] == l)].mean())
                                       for l in sorted(set(d["y_te"])) if l != V.BENIGN}}
                    res[f"{mode} | {cname} + {aname} | {tname}"] = r
                    rows.append([mode, cname, aname, tname, t1 if t1 <= 1 else "끔", q if q else "끔",
                                 f"{dr_va*100:.2f}", f"{fpr_cal*100:.3f}", f"{r['test_dr']*100:.2f}", f"{r['test_fpr']*100:.3f}",
                                 r["false_alarms"], f"{r['alarm_precision']*100:.2f}", f"{r['unseen_dr']*100:.1f}",
                                 f"{r['per_label']['Bot']*100:.1f}"])
                    print(" | ".join(map(str, rows[-1])), flush=True)
    res["_info"] = {"noisy_val_excluded": int(noisy_va.sum()), "calib_rows": int(calib.sum()),
                    "eval_test_rows": int(eval_te.sum())}

    V.save_json(res, "results_v2/exp5_hybrid.json")
    with open("results_v2/exp5_hybrid.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["보정", "분류기", "이상탐지", "목표", "t1(공격확률 기준)", "q(이상 백분위)", "검증 탐지율", "보정용 오탐률",
                    "테스트 탐지율", "테스트 오탐률", "테스트 헛경보", "경보 정밀도", "미학습 공격 탐지율", "Bot 탐지율"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
