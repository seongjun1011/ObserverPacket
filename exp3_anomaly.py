"""
실험 3 - 이상 탐지(비지도) 개선: '정상만' 학습해서 정상과 다른 것을 의심
비교: 전처리(표준화만 vs 로그 변환+표준화) x 모델(오토인코더 / 큰 오토인코더 / Isolation Forest / kNN 거리)

- 학습: 학습 구간의 정상(BENIGN) 30만 건만 사용 (공격 라벨은 전혀 보지 않음)
- 기준선(임계값): '검증 구간 정상'의 점수 99백분위(목표 오탐률 1%), 99.9백분위(0.1%) -> 테스트에 그대로 적용
- 평가: 테스트(공격 10종) + 학습에 없던 희귀 공격(Heartbleed, Infiltration)
결과: results_v2/exp3_anomaly.json / .csv
"""
import csv
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import v2lib as V

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class AE(nn.Module):
    def __init__(self, d, dims):
        super().__init__()
        enc, dec, prev = [], [], d
        for h in dims:
            enc += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        enc = enc[:-1]                                             # 병목층은 활성화 없음
        for h in list(reversed(dims[:-1])) + [d]:
            dec += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        dec = dec[:-1]
        self.net = nn.Sequential(*enc, *dec)

    def forward(self, x):
        return self.net(x)


def train_ae(Z, dims, epochs=20, seed=42):
    torch.manual_seed(seed)
    m = AE(Z.shape[1], dims).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    X = torch.from_numpy(Z).to(DEV)
    for ep in range(epochs):
        perm = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X), 1024):
            b = X[perm[i:i + 1024]]
            loss = ((m(b) - b) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()

    def score(Zq):
        out = []
        with torch.no_grad():
            for i in range(0, len(Zq), 65536):
                b = torch.from_numpy(Zq[i:i + 65536]).to(DEV)
                out.append(((m(b) - b) ** 2).mean(1).cpu().numpy())
        return np.concatenate(out)
    return score, m


def knn_scorer(Zref, k=5, n_ref=50_000, seed=42):
    """정상 기준 표본 5만 건 중 가장 가까운 k개까지의 평균 거리 (GPU 로 한 번에 계산)"""
    idx = np.random.RandomState(seed).choice(len(Zref), n_ref, replace=False)
    R = torch.from_numpy(Zref[idx]).to(DEV)

    def score(Zq):
        out = []
        for i in range(0, len(Zq), 4096):
            q = torch.from_numpy(Zq[i:i + 4096]).to(DEV)
            dist = torch.cdist(q, R)
            out.append(dist.topk(k, largest=False).values.mean(1).cpu().numpy())
        return np.concatenate(out)
    return score


def evaluate(name, score_fn, Zva, yva, Zte, yte_orig, Zun, yun):
    t0 = time.time()
    s_va, s_te, s_un = score_fn(Zva), score_fn(Zte), score_fn(Zun)
    secs = time.time() - t0
    benign_va = s_va[yva == V.BENIGN]
    th = {"1%": float(np.quantile(benign_va, 0.99)), "0.1%": float(np.quantile(benign_va, 0.999))}
    is_atk = yte_orig != V.BENIGN
    r = {"roc_auc": float(roc_auc_score(is_atk, s_te)), "pr_auc": float(average_precision_score(is_atk, s_te)),
         "score_secs": round(secs, 1), "thresholds": th}
    for k, t in th.items():
        alarm = s_te > t
        r[f"at_{k}"] = {
            "test_fpr": float(alarm[~is_atk].mean()), "detection_rate": float(alarm[is_atk].mean()),
            "alarm_precision": float(alarm[is_atk].sum() / max(alarm.sum(), 1)),
            "per_label": {l: float(alarm[yte_orig == l].mean()) for l in sorted(set(yte_orig)) if l != V.BENIGN},
            "unseen": {l: float((s_un[yun == l] > t).mean()) for l in V.UNSEEN},
        }
    a = r["at_1%"]
    print(f"{name:<34s} ROC-AUC {r['roc_auc']:.4f}  PR-AUC {r['pr_auc']:.4f} | 기준 1%: 탐지율 {a['detection_rate']*100:5.1f}%  "
          f"테스트 오탐률 {a['test_fpr']*100:5.2f}%  경보정밀도 {a['alarm_precision']*100:5.1f}%  "
          f"Bot {a['per_label']['Bot']*100:5.1f}%  Heartbleed {a['unseen']['Heartbleed']*100:5.1f}%  "
          f"Infiltration {a['unseen']['Infiltration']*100:5.1f}%", flush=True)
    return r


def main():
    d = V.load()
    ben = d["y_tr"] == V.BENIGN
    Xb = d["X_tr"][ben]
    yva, yte, yun = d["y_va"], d["y_te"], d["y_un"]
    yva_c = V.to_class(yva)
    res = {}
    for pname, make in [("표준화만", lambda: None), ("로그+표준화", lambda: V.Preproc(log=True).fit(Xb))]:
        if pname == "표준화만":                                    # v1 방식: StandardScaler + ±10 클립
            sc = StandardScaler().fit(Xb.astype(np.float64))
            tf = lambda X: np.clip(sc.transform(X.astype(np.float64)), -10, 10).astype(np.float32)
        else:
            pp = make()
            tf = pp.transform
        Zb, Zva, Zte, Zun = tf(Xb), tf(d["X_va"]), tf(d["X_te"]), tf(d["X_un"])
        args = (Zva, yva_c, Zte, yte, Zun, yun)

        t0 = time.time()
        sc_fn, _ = train_ae(Zb, [32, 16, 8])
        res[f"오토인코더(32-16-8) / {pname}"] = evaluate(f"AE 32-16-8 / {pname}", sc_fn, *args)
        sc_fn, _ = train_ae(Zb, [64, 32, 16])
        res[f"오토인코더(64-32-16) / {pname}"] = evaluate(f"AE 64-32-16 / {pname}", sc_fn, *args)
        iso = IsolationForest(n_estimators=200, max_samples=4096, n_jobs=-1, random_state=42).fit(Zb)
        res[f"Isolation Forest / {pname}"] = evaluate(f"IsolationForest / {pname}", lambda Z: -iso.score_samples(Z), *args)
        res[f"kNN 거리(k=5) / {pname}"] = evaluate(f"kNN(k=5) / {pname}", knn_scorer(Zb), *args)
        print(f"  ({pname} 전체 {time.time() - t0:.0f}초)")

    V.save_json(res, "results_v2/exp3_anomaly.json")
    with open("results_v2/exp3_anomaly.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["모델/전처리", "ROC-AUC", "PR-AUC", "탐지율@1%", "테스트오탐률@1%", "경보정밀도@1%",
                    "탐지율@0.1%", "테스트오탐률@0.1%", "Bot@1%", "Heartbleed@1%", "Infiltration@1%"])
        for k, r in res.items():
            a, b = r["at_1%"], r["at_0.1%"]
            w.writerow([k, f"{r['roc_auc']:.4f}", f"{r['pr_auc']:.4f}", f"{a['detection_rate']*100:.2f}",
                        f"{a['test_fpr']*100:.2f}", f"{a['alarm_precision']*100:.2f}", f"{b['detection_rate']*100:.2f}",
                        f"{b['test_fpr']*100:.3f}", f"{a['per_label']['Bot']*100:.1f}",
                        f"{a['unseen']['Heartbleed']*100:.1f}", f"{a['unseen']['Infiltration']*100:.1f}"])


if __name__ == "__main__":
    main()
