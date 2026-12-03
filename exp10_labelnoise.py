"""
실험 10 - '정상'으로 표시된 포트 스캔을 모델과 무관한 규칙으로 골라내고 모델을 다시 비교

배경: 실험 8 에서 안정화한 LightGBM 의 검증 구간 오탐이 약 14.7% 였는데, 그 플로우가 거의 전부 같은 모양
      (TCP 초기 창 1024, 보낸 패킷 1~2개, 보낸 데이터 4바이트 이하, 수십 us, 서로 다른 포트 약 1,000개) -> Nmap 기본 SYN 스캔의 흔적
      학습 라벨의 PortScan 과도 같은 모양이라 목요일 오후 내부 스캔이 BENIGN 으로 표시된 것으로 판단 (IP 열이 없어 추정)
규칙(모델 예측을 쓰지 않음): BENIGN 이면서 Init_Win_bytes_forward == 1024, Total Fwd Packets <= 2, Total Length of Fwd Packets <= 4, Flow Duration <= 1000us
(1) 구간별 해당 건수와 포트 수, 같은 규칙이 실제 PortScan 라벨을 얼마나 맞히나
(2) 검증: 실험 8 의 시간 순서 교차 검증을 이 행들을 '평가에서만' 빼고 다시 요약 -> 테스트 없이 선택
(2-1) 차단 기준값은 모델마다 다를 수 있으므로 격자에서 고름: 네 번의 평가에서 최악 오탐률 0.1% 이하인 값 중 평균 탐지율 최대 (실험 5 와 같은 규칙)
(3) 테스트: 후보 전부를 평가(기준값은 (2-1)에서 정한 것도 함께). 원본 라벨 그대로 / 의심 행 제외 둘 다 보고. seed 3개 평균
결과: results_v2/exp10_labelnoise.json / exp10_test.csv
"""
import time

import numpy as np
import pandas as pd

import v2lib as V
from exp8_timecv import PARTS, models, p_attack, time_part

CAND = ["RF 50/10", "RF 100/20", "LightGBM 안정화", "LightGBM 균형·안정화"]
SEEDS = [42, 0, 1]
GRID = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def scan_like(X, feats):
    c = {n: i for i, n in enumerate(feats)}
    return ((X[:, c["Init_Win_bytes_forward"]] == 1024) & (X[:, c["Total Fwd Packets"]] <= 2)
            & (X[:, c["Total Length of Fwd Packets"]] <= 4) & (X[:, c["Flow Duration"]] <= 1000))


def rates(p, y, drop):
    atk, ben = y != V.BENIGN, (y == V.BENIGN)
    o = {}
    for t in GRID:
        o[f"dr_{t}"] = float((p[atk] >= t).mean())
        o[f"fpr_raw_{t}"] = float((p[ben] >= t).mean())
        o[f"fpr_clean_{t}"] = float((p[ben & ~drop] >= t).mean())
        o[f"fa_clean_{t}"] = int((p[ben & ~drop] >= t).sum())
    o["scan_flagged_0.5"] = float((p[ben & drop] >= 0.5).mean()) if (ben & drop).any() else None
    return o


def main():
    t0 = time.time()
    d = V.load()
    feats = list(d["feats"])
    port = feats.index("Destination Port")
    y = {s: V.to_class(d[f"y_{s}"]).astype(str) for s in ["tr", "va", "te"]}
    sus = {s: scan_like(d[f"X_{s}"], feats) & (y[s] == V.BENIGN) for s in y}
    res = {"counts": {s: {"n_benign": int((y[s] == V.BENIGN).sum()), "suspect": int(sus[s].sum()),
                          "unique_ports": int(len(np.unique(d[f"X_{s}"][sus[s], port]))),
                          "portscan_rows": int((y[s] == "PortScan").sum()),
                          "portscan_matching_rule": int((scan_like(d[f"X_{s}"], feats) & (y[s] == "PortScan")).sum())} for s in y}}
    print(res["counts"], flush=True)

    part, rows = time_part(d["y_tr"]), []
    folds = [(f"{k}->{k + 1}/4", part < k, d["X_tr"][part == k], y["tr"][part == k], sus["tr"][part == k]) for k in range(1, PARTS)]
    folds.append(("학습->검증", np.ones(len(part), bool), d["X_va"], y["va"], sus["va"]))
    for name in CAND:
        for f, m, Xb, yb, s in folds:
            rows.append({"model": name, "fold": f, **rates(p_attack(models()[name].fit(d["X_tr"][m], y["tr"][m]), Xb), yb, s)})
    df = pd.DataFrame(rows)
    g = df.groupby("model", sort=False)
    summ = pd.DataFrame({"dr_mean": g["dr_0.6"].mean(), "dr_min": g["dr_0.6"].min(), "fpr_clean_mean": g["fpr_clean_0.6"].mean(),
                         "fpr_clean_worst": g["fpr_clean_0.6"].max()})
    ok = summ[summ.fpr_clean_worst <= 0.001]
    res["cv"] = {"summary": summ.to_dict("index"), "folds": rows, "lowest_worst_fpr": summ.fpr_clean_worst.idxmin(),
                 "best_dr_under_0.1pct": ok.dr_mean.idxmax() if len(ok) else None}
    print((summ * 100).round(3).to_string(), "\n최악 오탐 최소:", res["cv"]["lowest_worst_fpr"], "/ 최악 오탐 0.1% 이하 중 탐지율 최대:", res["cv"]["best_dr_under_0.1pct"], flush=True)

    # 모델별 차단 기준값 선택 (테스트를 보지 않음)
    pick = {}
    for name in CAND:
        r = df[df.model == name]
        c = [(r[f"dr_{t}"].mean(), t, r[f"fpr_clean_{t}"].max()) for t in GRID if r[f"fpr_clean_{t}"].max() <= 0.001]
        if c:
            dr, t, w = max(c)
            pick[name] = {"t_block": t, "cv_dr_mean": float(dr), "cv_fpr_worst": float(w)}
    res["cv"]["threshold_pick"] = pick
    res["cv"]["selected_by_rule"] = max(pick, key=lambda n: pick[n]["cv_dr_mean"])
    print("기준값 선택:", pick, "->", res["cv"]["selected_by_rule"], flush=True)

    out = []
    for name in CAND:
        for s in SEEDS:
            m = models()[name].set_params(random_state=s).fit(d["X_tr"], y["tr"])
            p = p_attack(m, d["X_te"])
            out.append({"model": name, "seed": s, **rates(p, y["te"], sus["te"]),
                        **{f"cls_{c}": float((p[y["te"] == c] >= .5).mean()) for c in V.CLASSES if c != V.BENIGN},
                        **{f"unseen_{l}": float((p_attack(m, d["X_un"][d["y_un"] == l]) >= .5).mean()) for l in V.UNSEEN}})
        print(name, {k: f"{np.mean([r[k] for r in out if r['model'] == name]) * 100:.3f}" for k in out[-1] if k not in ("model", "seed") and not k.startswith("fa_") and out[-1][k] is not None}, flush=True)
    T = pd.DataFrame(out)
    T.to_csv("results_v2/exp10_test.csv", index=False, encoding="utf-8-sig")
    num = T.drop(columns=["seed"]).groupby("model", sort=False).agg(["mean", "std"])
    res["test"] = {m: {c: {"mean": float(num.loc[m, (c, "mean")]), "std": float(num.loc[m, (c, "std")])} for c in num.columns.levels[0]} for m in num.index}
    for m, k in pick.items():
        k["test"] = {c: res["test"][m][f"{c}_{k['t_block']}"] for c in ("dr", "fpr_clean", "fpr_raw")}
        print("테스트 @ 선택한 기준값", m, k["t_block"], {c: f"{v['mean'] * 100:.3f}±{v['std'] * 100:.3f}" for c, v in k["test"].items()}, flush=True)
    # 1건 추론 지연 (서버와 같은 단일 스레드. RF 는 서버가 쓰는 FastForest)
    from ids_serving import FastForest
    X1 = d["X_te"][np.random.RandomState(0).choice(len(d["X_te"]), 300, replace=False)]
    rf, gb = models()["RF 50/10"].fit(d["X_tr"], y["tr"]), models()["LightGBM 안정화"].fit(d["X_tr"], y["tr"])
    ff = FastForest(rf)
    def lat(f):
        ts = []
        for r in X1:
            a = time.perf_counter(); f(r); ts.append((time.perf_counter() - a) * 1000)
        return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}
    res["latency"] = {"RF 50/10 (FastForest)": lat(ff.predict_proba_one),
                      "LightGBM 안정화 (Booster)": lat(lambda r: gb.booster_.predict(r.reshape(1, -1), num_threads=1))}
    print(res["latency"])
    res["secs"] = round(time.time() - t0)
    V.save_json(res, "results_v2/exp10_labelnoise.json")


if __name__ == "__main__":
    main()
