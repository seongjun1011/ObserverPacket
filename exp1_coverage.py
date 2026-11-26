"""
실험 1 - 탐지 범위 확대: 5종만 아는 기존 모델 vs 11클래스(공격 10종)로 새로 학습한 모델
같은 v2 테스트 구간(시간상 마지막 20%, 실제 비율 그대로)에서 비교합니다.
결과: results_v2/exp1_coverage.json, 화면 표
"""
import time

import joblib
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import ids_core as core
import v2lib as V


def per_label_detect(y_orig, pred_cls):
    """원본 라벨별 '공격이라고 울린 비율'(정상은 오탐률)"""
    out = {}
    for l in sorted(set(y_orig), key=lambda s: (s != V.BENIGN, s)):
        m = y_orig == l
        out[l] = {"n": int(m.sum()), "alarm_rate": float((pred_cls[m] != V.BENIGN).mean())}
    return out


def main():
    d = V.load()
    feats = list(d["feats"])
    y_te = V.to_class(d["y_te"])
    res = {}

    # (A) 기존 모델: models_block (5종, RF 50그루·깊이 10)
    meta = json.load(open("models_block/meta.json", encoding="utf-8"))
    assert meta["feature_names"] == feats, "피처 순서가 다름"
    scaler = joblib.load("models_block/scaler.joblib")
    rf_old = joblib.load("models_block/rf_classifier.joblib")
    rf_old.n_jobs = -1
    z = core.transform(scaler, d["X_te"])
    pred_old = np.array(meta["classes"], dtype=object)[rf_old.predict(z).astype(int)]
    res["old_5class"] = {"ids": V.ids_metrics(y_te, pred_old), "per_label": per_label_detect(d["y_te"], pred_old)}

    # (B) 새 모델: 11클래스, 같은 설정(RF 50그루·깊이 10)
    t0 = time.time()
    y_tr = V.to_class(d["y_tr"])
    rf = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
    rf.fit(d["X_tr"], y_tr)                                    # 트리 모델은 스케일링 불필요
    pred_new = rf.predict(d["X_te"])
    res["new_11class"] = {"ids": V.ids_metrics(y_te, pred_new), "per_label": per_label_detect(d["y_te"], pred_new),
                          "report": V.class_report(y_te, pred_new, V.CLASSES), "fit_secs": round(time.time() - t0, 1)}
    V.save_json(res, "results_v2/exp1_coverage.json")

    print(f"{'원본 라벨':<28s}{'건수':>8s}  {'기존 5종 모델':>12s}  {'새 11클래스':>11s}   (경보율: 정상=오탐률, 공격=탐지율)")
    for l, v in res["new_11class"]["per_label"].items():
        print(f"{l:<28s}{v['n']:>8,d}  {res['old_5class']['per_label'][l]['alarm_rate']*100:>11.2f}%  {v['alarm_rate']*100:>10.2f}%")
    for k in ["old_5class", "new_11class"]:
        m = res[k]["ids"]
        print(f"[{k}] 탐지율 {m['detection_rate']*100:.2f}%  오탐률 {m['fpr']*100:.3f}%  경보 정밀도 {m['alarm_precision']*100:.2f}%  "
              f"헛경보 {m['false_alarms']:,}  놓친 공격 {m['missed']:,}")
    print(f"새 모델 Macro F1 {res['new_11class']['report']['macro_f1']*100:.2f}%")
    for c, v in res["new_11class"]["report"]["per_class"].items():
        print(f"   {c:<18s} P {v['precision']*100:6.2f}  R {v['recall']*100:6.2f}  F1 {v['f1']*100:6.2f}")


if __name__ == "__main__":
    main()
