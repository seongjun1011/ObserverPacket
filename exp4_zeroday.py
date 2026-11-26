"""
실험 4 - 미지(Zero-day) 공격 평가: Leave-one-family-out
공격 계열 하나(예: DoS 4종 전체)를 학습에서 통째로 빼고 분류기를 학습 -> 테스트에서 그 계열을 잡는지 확인.
  - 오용 탐지(RF 100그루·깊이 20): 정상이 아닌 '아무 공격 유형'으로라도 판정하면 경보로 인정
  - 이상 탐지(오토인코더/로그, kNN/표준화): 정상만 학습하므로 계열 제외와 무관 (한 번만 학습)
  - 하이브리드(OR): 둘 중 하나라도 경보
추가로, 원래부터 학습에 없던 Heartbleed / Infiltration 도 전체 분류기로 평가.
결과: results_v2/exp4_zeroday.json / .csv
"""
import csv

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import v2lib as V
from exp3_anomaly import knn_scorer, train_ae


def main():
    d = V.load()
    ytr, yva, yte = V.to_class(d["y_tr"]), V.to_class(d["y_va"]), V.to_class(d["y_te"])
    fam_tr = np.array([V.FAMILY.get(c, "-") for c in ytr])
    fam_te = np.array([V.FAMILY.get(c, "-") for c in yte])
    ben_te = yte == V.BENIGN

    # 이상 탐지 2종: 정상만 학습, 임계값 = 검증 정상 99백분위
    Xb = d["X_tr"][ytr == V.BENIGN]
    pp = V.Preproc(log=True).fit(Xb)
    ae_score, _ = train_ae(pp.transform(Xb), [32, 16, 8])
    sc = StandardScaler().fit(Xb.astype(np.float64))
    tf = lambda X: np.clip(sc.transform(X.astype(np.float64)), -10, 10).astype(np.float32)
    knn = knn_scorer(tf(Xb))
    anom = {}
    for name, f in [("AE", lambda X: ae_score(pp.transform(X))), ("kNN", lambda X: knn(tf(X)))]:
        th = np.quantile(f(d["X_va"][yva == V.BENIGN]), 0.99)
        anom[name] = {"te": f(d["X_te"]) > th, "un": f(d["X_un"]) > th}
        print(f"{name}: 테스트 정상 오탐률 {anom[name]['te'][ben_te].mean()*100:.2f}%", flush=True)

    res, rows = {}, []
    fams = ["DoS", "DDoS", "PortScan", "BruteForce", "WebAttack", "Bot", None]   # None = 아무것도 빼지 않은 기준 모델
    for fam in fams:
        keep = fam_tr != fam
        rf = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42).fit(d["X_tr"][keep], ytr[keep])
        sup_te = rf.predict(d["X_te"]) != V.BENIGN
        if fam is None:                                           # 기준 모델로 원래부터 없던 희귀 공격 평가
            sup_un = rf.predict(d["X_un"]) != V.BENIGN
            for l in V.UNSEEN:
                m = d["y_un"] == l
                r = {"n": int(m.sum()), "supervised": float(sup_un[m].mean())}
                for a in anom:
                    r[a] = float(anom[a]["un"][m].mean())
                    r[f"hybrid_{a}"] = float((sup_un | anom[a]["un"])[m].mean())
                res[f"원래 미학습: {l}"] = r
                rows.append([f"원래 미학습: {l}", r["n"], *[f"{r[k]*100:.1f}" for k in
                             ["supervised", "AE", "kNN", "hybrid_AE", "hybrid_kNN"]], "-", "-"])
            res["기준(모두 학습)"] = {"supervised_fpr": float(sup_te[ben_te].mean())}
            continue
        m = fam_te == fam
        r = {"n": int(m.sum()), "supervised": float(sup_te[m].mean()), "supervised_fpr": float(sup_te[ben_te].mean())}
        # 무엇으로 오인했나 (빠진 계열을 다른 공격 유형으로라도 판정했는지)
        pred_m = rf.predict(d["X_te"][m])
        r["predicted_as"] = {k: int(v) for k, v in zip(*np.unique(pred_m, return_counts=True))}
        for a in anom:
            r[a] = float(anom[a]["te"][m].mean())
            hyb = sup_te | anom[a]["te"]
            r[f"hybrid_{a}"] = float(hyb[m].mean())
            r[f"hybrid_{a}_fpr"] = float(hyb[ben_te].mean())
        res[f"제외: {fam}"] = r
        rows.append([f"제외: {fam}", r["n"], *[f"{r[k]*100:.1f}" for k in ["supervised", "AE", "kNN", "hybrid_AE", "hybrid_kNN"]],
                     f"{r['supervised_fpr']*100:.2f}", f"{r['hybrid_kNN_fpr']*100:.2f}"])
        print(" | ".join(map(str, rows[-1])), "| 오인:", r["predicted_as"], flush=True)

    for row in rows[-2:]:
        print(" | ".join(map(str, row)))
    V.save_json(res, "results_v2/exp4_zeroday.json")
    with open("results_v2/exp4_zeroday.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["미지 공격", "건수", "오용탐지(RF)", "이상탐지 AE", "이상탐지 kNN", "하이브리드 RF+AE", "하이브리드 RF+kNN",
                    "RF 정상 오탐률", "RF+kNN 정상 오탐률"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
