"""
실험 9 - 데이터 점검: (1) 학습·테스트 사이에 같은 플로우가 남아 있나 (2) 목적지 포트 번호에 얼마나 의존하나

(1) 정제 단계에서 완전 중복을 지웠지만 '피처는 같고 라벨만 다른' 행과 float32 변환 뒤 같아지는 행은 남을 수 있음
    -> 학습에 있는 피처 벡터가 테스트에도 나오는 비율을 세고, 그 행을 뺀 테스트로 다시 평가
(2) 'Destination Port' 는 이 데이터에서 공격 대상 서버가 고정돼 있어 지름길 특징이 될 수 있음 -> 빼고 학습해 비교 (seed 3개)
결과: results_v2/exp9_audit.json
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import v2lib as V

SEEDS = [42, 0, 1]


def keys(X):
    X = np.ascontiguousarray(X + 0.0)                                  # -0.0 -> 0.0
    return X.view(np.dtype((np.void, X.dtype.itemsize * X.shape[1]))).ravel()


def score(m, X, y, mask=None):
    p = 1 - m.predict_proba(X)[:, list(m.classes_).index(V.BENIGN)]
    mask = np.ones(len(y), bool) if mask is None else mask
    atk = (y != V.BENIGN) & mask
    ben = (y == V.BENIGN) & mask
    return {"dr_0.5": float((p[atk] >= .5).mean()), "fpr_0.5": float((p[ben] >= .5).mean()),
            "dr_0.6": float((p[atk] >= .6).mean()), "fpr_0.6": float((p[ben] >= .6).mean()),
            "per_class": {c: float((p[(y == c) & mask] >= .5).mean()) for c in V.CLASSES if c != V.BENIGN}}


def main():
    d = V.load()
    ytr, yte = V.to_class(d["y_tr"]).astype(str), V.to_class(d["y_te"]).astype(str)
    tr = set(k.tobytes() for k in keys(d["X_tr"]))
    dup = np.array([k.tobytes() in tr for k in keys(d["X_te"])])
    res = {"overlap_rows": int(dup.sum()), "overlap_rate": float(dup.mean()),
           "overlap_by_class": {c: int(dup[yte == c].sum()) for c in V.CLASSES}}
    print(res, flush=True)
    port = list(d["feats"]).index("Destination Port")
    keep = np.arange(len(d["feats"])) != port
    out = {"with_port": [], "with_port_no_overlap": [], "without_port": []}
    for s in SEEDS:
        mk = lambda: RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=s)
        m = mk().fit(d["X_tr"], ytr)
        out["with_port"].append(score(m, d["X_te"], yte))
        out["with_port_no_overlap"].append(score(m, d["X_te"], yte, ~dup))
        res["port_importance"] = float(m.feature_importances_[port])
        out["without_port"].append(score(mk().fit(d["X_tr"][:, keep], ytr), d["X_te"][:, keep], yte))
    for k, v in out.items():
        res[k] = {m: {"mean": float(np.mean([r[m] for r in v])), "std": float(np.std([r[m] for r in v], ddof=1))}
                  for m in ["dr_0.5", "fpr_0.5", "dr_0.6", "fpr_0.6"]}
        res[k]["per_class"] = {c: float(np.mean([r["per_class"][c] for r in v])) for c in v[0]["per_class"]}
        print(k, {m: f"{x['mean']*100:.3f}±{x['std']*100:.3f}" for m, x in res[k].items() if m != "per_class"},
              {c: round(x * 100, 1) for c, x in res[k]["per_class"].items()}, flush=True)
    V.save_json(res, "results_v2/exp9_audit.json")


if __name__ == "__main__":
    main()
