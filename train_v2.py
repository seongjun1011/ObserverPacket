"""
v2 서버용 최종 모델 학습 + 3단 판정 파이프라인 평가 (실험 1~5 의 결론을 하나로 묶음)

  분류기  : Random Forest 50그루·깊이 10 (11클래스) - 실험 2·5: 오탐률이 시기와 무관하게 안정 (검증·테스트 모두 0.1% 미만)
  이상 탐지: kNN 거리 (정상 기준 표본 5,000개, k=5, 표준화+클립) - 실험 3·4: 미학습 공격(Heartbleed·Infiltration)에 강함
           기준 표본 수는 지연·정상 오경보를 보고 결정 (5천: 0.85ms, 정상 오경보 0.24% / 5만: 7.2ms, 1.87%)
  판정    : 차단 후보(BLOCK)  p_atk >= 0.6  (IPS 엔진이 같은 IP 반복까지 확인한 뒤 실제 차단)
            경보(ALERT)       p_atk >= 0.5
            미지 의심(REVIEW) 분류기는 정상인데 이상 점수 > 검증 정상 99.95 백분위
            통과(ALLOW)       그 외
  ※ 이상 탐지 기준선은 '라벨 오류 의심'(목요일 오후 정상 중 PortScan 확신 플로우)을 뺀 검증 정상으로 계산

실행: python train_v2.py      (cache/v2_split.npz 가 없으면 data/cic_ids2017_all.csv 로 먼저 만듦)
산출: models_v2/ (rf.joblib, knn_scaler.joblib, knn_ref.npy, meta.json, test_samples.csv)
      results_v2/final_pipeline.json
"""
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import v2lib as V

OUT = "models_v2"
T_ALERT, T_BLOCK, KNN_Q, KNN_K, KNN_REF = 0.5, 0.6, 0.9995, 5, 5000


def knn_score(Z, R, k=KNN_K, chunk=8192):
    """정상 기준 표본 R 중 가장 가까운 k개까지의 평균 유클리드 거리 (서버와 같은 계산)"""
    R2 = (R.astype(np.float64) ** 2).sum(1)
    out = []
    for i in range(0, len(Z), chunk):
        q = Z[i:i + chunk].astype(np.float64)
        d2 = np.maximum(R2[None, :] - 2 * q @ R.T.astype(np.float64) + (q ** 2).sum(1)[:, None], 0)
        out.append(np.sqrt(np.partition(d2, k, axis=1)[:, :k]).mean(1))
    return np.concatenate(out)


def decide(p_atk, anom, knn_th):
    act = np.full(len(p_atk), "ALLOW", dtype=object)
    act[(p_atk < T_ALERT) & (anom > knn_th)] = "REVIEW"
    act[p_atk >= T_ALERT] = "ALERT"
    act[p_atk >= T_BLOCK] = "BLOCK"
    return act


def fit_pipeline(d, ytr, yva, seed=42):
    """분류기 + kNN 이상 탐지 학습, 검증 정상으로 kNN 기준선 결정. seed 는 RF 무작위성·kNN 기준 표본 추출에 쓰임"""
    rf = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=seed).fit(d["X_tr"], ytr)
    cls = list(rf.classes_)
    Xb = d["X_tr"][ytr == V.BENIGN]
    sc = StandardScaler().fit(Xb.astype(np.float64))
    R = np.clip(sc.transform(Xb.astype(np.float64)), -10, 10).astype(np.float32)
    R = R[np.random.RandomState(seed).choice(len(Xb), KNN_REF, replace=False)]
    # 이상 탐지 기준선: 검증 정상(라벨 오류 의심 제외)의 99.95 백분위
    P_va = rf.predict_proba(d["X_va"])
    noisy = (yva == V.BENIGN) & (P_va[:, cls.index("PortScan")] >= 0.99)
    knn_th = float(np.quantile(knn_score(transform(sc, d["X_va"][(yva == V.BENIGN) & ~noisy]), R), KNN_Q))
    return rf, sc, R, knn_th, int(noisy.sum())


def transform(sc, X):
    return np.clip(sc.transform(X.astype(np.float64)), -10, 10).astype(np.float32)


def evaluate(rf, sc, R, knn_th, X, y_orig):
    """원본 라벨별 판정 건수 표 + (정상이 섞여 있으면) 요약 지표"""
    P = rf.predict_proba(X)
    act = decide(1 - P[:, list(rf.classes_).index(V.BENIGN)], knn_score(transform(sc, X), R), knn_th)
    tab = pd.crosstab(pd.Series(y_orig, name="label"), pd.Series(act, name="action"))
    counts = {l: {a: int(tab.loc[l].get(a, 0)) for a in ["ALLOW", "ALERT", "BLOCK", "REVIEW"]} for l in tab.index}
    atk = y_orig != V.BENIGN
    summary = None
    if (~atk).any():
        summary = {
            "detection_rate_any": float((act[atk] != "ALLOW").mean()),
            "detection_rate_alert_or_block": float(np.isin(act[atk], ["ALERT", "BLOCK"]).mean()),
            "benign_block_rate": float((act[~atk] == "BLOCK").mean()),
            "benign_alert_or_block_rate": float(np.isin(act[~atk], ["ALERT", "BLOCK"]).mean()),
            "benign_review_rate": float((act[~atk] == "REVIEW").mean()),
        }
    return tab, counts, summary


def main():
    t0 = time.time()
    d = V.load()
    ytr, yva, yte = V.to_class(d["y_tr"]), V.to_class(d["y_va"]), V.to_class(d["y_te"])
    os.makedirs(OUT, exist_ok=True)

    rf, sc, R, knn_th, n_noisy = fit_pipeline(d, ytr, yva, seed=42)
    cls = list(rf.classes_)

    # 테스트 + 미학습 공격에 3단 판정 적용
    res = {"label_noise_excluded_from_val": n_noisy, "knn_threshold": knn_th}
    for split, X, y_orig in [("test", d["X_te"], d["y_te"]), ("unseen", d["X_un"], d["y_un"])]:
        tab, res[split], summary = evaluate(rf, sc, R, knn_th, X, y_orig)
        print(f"\n[{split}] 원본 라벨별 판정 건수 (BLOCK=차단 후보, ALERT=경보, REVIEW=미지 의심)")
        print(tab.to_string())
        if summary:
            res["test_summary"] = summary
            print({k: f"{v*100:.3f}%" for k, v in summary.items()})

    # 서버용 산출물
    rf.n_jobs = 1
    joblib.dump(rf, os.path.join(OUT, "rf.joblib"))
    joblib.dump(sc, os.path.join(OUT, "knn_scaler.joblib"))
    np.save(os.path.join(OUT, "knn_ref.npy"), R)
    V.save_json({
        "version": 2, "classes": cls, "feature_names": list(d["feats"]),
        "rf_importances": [float(v) for v in rf.feature_importances_],
        "classifier": "Random Forest (50그루·깊이 10)", "anomaly": f"kNN 거리 (k={KNN_K}, 정상 기준 {KNN_REF:,}개)",
        "thresholds": {"alert": T_ALERT, "block": T_BLOCK, "knn": knn_th, "knn_quantile": KNN_Q, "knn_k": KNN_K},
        "split": "시간 순서 70/10/20 (v2)", "data_file": "cic_ids2017_all.csv", "unseen_labels": V.UNSEEN,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_train": int(len(ytr)), "n_test": int(len(yte)),
    }, os.path.join(OUT, "meta.json"))

    # 시뮬레이터·공격 주입용 테스트 표본 (학습에 쓰지 않은 구간만). Label = 학습 클래스 이름, 미학습 공격은 원래 이름
    rng = np.random.RandomState(42)
    parts = []
    for c in pd.unique(yte):
        idx = np.where(yte == c)[0]
        n = 6000 if c == V.BENIGN else 1000          # 저장소에 올릴 수 있게 작게 (약 4MB)
        parts.append(np.sort(rng.choice(idx, min(n, len(idx)), replace=False)))
    idx = np.concatenate(parts)
    samp = pd.DataFrame(d["X_te"][idx], columns=d["feats"])
    samp["Label"] = yte[idx]
    un = pd.DataFrame(d["X_un"], columns=d["feats"])
    un["Label"] = d["y_un"]
    pd.concat([samp, un]).to_csv(os.path.join(OUT, "test_samples.csv"), index=False)

    V.save_json(res, "results_v2/final_pipeline.json")
    print(f"\n저장: {OUT}/  ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
