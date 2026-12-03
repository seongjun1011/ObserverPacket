"""
실험 8 보충 - 안정화한 LightGBM 이 검증 구간 정상의 약 15% 를 공격이라 한 이유 확인
그 플로우를 (예측 클래스, 목적지 포트 수, 패킷 수, 지속시간)으로 요약하고, 같은 플로우에 RF 50/10 이 준 확률과 학습 PortScan 과의 유사성을 비교
결과: results_v2/exp8b_diagnose.json
"""
import numpy as np
import pandas as pd

import v2lib as V
from exp8_timecv import models, p_attack

COLS = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
        "SYN Flag Count", "PSH Flag Count", "ACK Flag Count", "Init_Win_bytes_forward"]


def describe(F):
    s = {c: {"median": float(F[c].median()), "p10": float(F[c].quantile(.1)), "p90": float(F[c].quantile(.9))} for c in COLS}
    return {"n": len(F), "unique_dst_ports": int(F["Destination Port"].nunique()), "top_ports": {int(k): int(v) for k, v in F["Destination Port"].value_counts().head(5).items()},
            "packets_le2": float(((F["Total Fwd Packets"] + F["Total Backward Packets"]) <= 2).mean()), **s}


def main():
    d = V.load()
    ytr, yva = V.to_class(d["y_tr"]).astype(str), V.to_class(d["y_va"]).astype(str)
    gb, rf = models()["LightGBM 안정화"].fit(d["X_tr"], ytr), models()["RF 50/10"].fit(d["X_tr"], ytr)
    ben = np.where(yva == V.BENIGN)[0]
    X = d["X_va"][ben]
    pg, pr = p_attack(gb, X), p_attack(rf, X)
    hit = pg >= 0.6
    pred = np.array(gb.classes_)[gb.predict_proba(X).argmax(1)]
    F = pd.DataFrame(X, columns=d["feats"])
    pos = np.where(hit)[0] / len(X)
    res = {"n_benign_val": len(X), "n_flagged": int(hit.sum()), "pred_class": pd.Series(pred[hit]).value_counts().to_dict(),
           "position_in_val": [float(np.quantile(pos, q)) for q in (0, .05, .5, .95, 1)],
           "flagged": describe(F[hit]), "not_flagged": describe(F[~hit]),
           "train_portscan": describe(pd.DataFrame(d["X_tr"][ytr == "PortScan"], columns=d["feats"])),
           "rf_prob_on_flagged": {"median": float(np.median(pr[hit])), "p90": float(np.quantile(pr[hit], .9)), "ge0.1": float((pr[hit] >= .1).mean())},
           "rf_prob_on_not_flagged_median": float(np.median(pr[~hit]))}
    for k, v in res.items():
        print(k, v)
    V.save_json(res, "results_v2/exp8b_diagnose.json")


if __name__ == "__main__":
    main()
