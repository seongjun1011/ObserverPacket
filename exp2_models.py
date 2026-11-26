"""
실험 2 - 오용 탐지 모델 강화: Random Forest vs LightGBM, 클래스 가중치 유무
- 모델 선택·조기 종료는 '검증 구간'으로만, 테스트는 마지막에 한 번 평가
- 지연: 요청 1건(1행) 추론 시간을 단일 스레드로 측정 (서버와 같은 조건)
결과: results_v2/exp2_models.json, results_v2/exp2_models.csv
"""
import csv
import time

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import v2lib as V


def class_weights(y, power):
    """희귀 클래스 가중치 = (가장 많은 클래스 수 / 그 클래스 수) ^ power
    power=1 이면 완전 균형(희귀 클래스가 과하게 커져 정상 오탐이 늘 수 있음), 0.5 는 절충(제곱근)"""
    u, n = np.unique(y, return_counts=True)
    w = {c: (n.max() / k) ** power for c, k in zip(u, n)}
    return np.array([w[c] for c in y]), w


def latency_ms(predict, X, n=300):
    rows = X[np.random.RandomState(0).choice(len(X), n, replace=False)]
    predict(rows[:1])                                                  # 첫 호출 준비 시간 제외
    ts = []
    for r in rows:
        t = time.perf_counter()
        predict(r.reshape(1, -1))
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def main():
    d = V.load()
    Xtr, Xva, Xte = d["X_tr"], d["X_va"], d["X_te"]
    ytr, yva, yte = V.to_class(d["y_tr"]), V.to_class(d["y_va"]), V.to_class(d["y_te"])
    cls = np.array(V.CLASSES)
    cid = {c: i for i, c in enumerate(cls)}
    itr, iva = np.array([cid[c] for c in ytr]), np.array([cid[c] for c in yva])

    configs = []
    for depth, trees in [(10, 50), (20, 100)]:
        for wname, cw in [("없음", None), ("균형", "balanced_subsample")]:
            configs.append((f"RF {trees}그루·깊이 {depth} / 가중치 {wname}", "rf", dict(n_estimators=trees, max_depth=depth, class_weight=cw)))
    for wname, p in [("없음", 0.0), ("제곱근", 0.5), ("균형", 1.0)]:
        configs.append((f"LightGBM / 가중치 {wname}", "lgb", dict(power=p)))

    rows, res = [], {}
    for name, kind, kw in configs:
        t0 = time.time()
        if kind == "rf":
            m = RandomForestClassifier(n_jobs=-1, random_state=42, **kw).fit(Xtr, itr)
            m.n_jobs = 1
            predict = m.predict
            n_trees = kw["n_estimators"]
        else:
            sw, _ = class_weights(itr, kw["power"])
            m = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.1, num_leaves=63, min_child_samples=10,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42,
                                   n_jobs=-1, verbose=-1)
            m.fit(Xtr, itr, sample_weight=sw, eval_set=[(Xva, iva)],
                  callbacks=[lgb.early_stopping(30, verbose=False)])      # 검증 손실이 30라운드 동안 안 줄면 중단
            m.set_params(n_jobs=1)
            predict = m.predict
            n_trees = m.best_iteration_
        fit_s = time.time() - t0
        out = {}
        for split, X, y in [("val", Xva, yva), ("test", Xte, yte)]:
            pred = cls[predict(X).astype(int)] if kind == "rf" else cls[m.predict(X, num_threads=8).astype(int)]
            out[split] = {"ids": V.ids_metrics(y, pred), "report": V.class_report(y, pred, list(cls))}
        lat = latency_ms(predict, Xte)
        res[name] = {**out, "latency_ms_median": lat[0], "latency_ms_p95": lat[1], "fit_secs": round(fit_s, 1),
                     "n_trees_or_rounds": int(n_trees)}
        t, v = out["test"], out["val"]
        rows.append([name, f"{v['report']['macro_f1']*100:.2f}", f"{t['report']['macro_f1']*100:.2f}",
                     f"{t['ids']['detection_rate']*100:.2f}", f"{t['ids']['fpr']*100:.3f}", t["ids"]["false_alarms"],
                     f"{t['report']['per_class']['Bot']['recall']*100:.1f}",
                     f"{t['report']['per_class']['DoS Hulk']['recall']*100:.1f}",
                     f"{t['report']['per_class']['DoS slowloris']['recall']*100:.1f}",
                     f"{lat[0]:.2f}", f"{lat[1]:.2f}", int(n_trees), round(fit_s)])
        print(" | ".join(map(str, rows[-1])), flush=True)

    head = ["모델", "검증 Macro F1", "테스트 Macro F1", "탐지율", "오탐률", "헛경보", "Bot 재현율", "Hulk 재현율",
            "slowloris 재현율", "지연 중앙값(ms)", "지연 p95(ms)", "트리/라운드", "학습(초)"]
    with open("results_v2/exp2_models.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    V.save_json(res, "results_v2/exp2_models.json")


if __name__ == "__main__":
    main()
