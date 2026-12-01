"""
분석가 피드백 반영 - '미지 의심(REVIEW) -> 분석가 확인 -> 반영' 순환의 마지막 단계

반영 방식 두 가지를 비교함 (실험 7)
  A. RF 재학습 : 학습 데이터 + 피드백(행마다 가중치)으로 분류기를 다시 학습
                 -> 실험 결과 '재학습 자체'가 불안정: 정상 9건만 더 넣어도 금요일 DDoS 경계의 정상 플로우 수천 건이
                    DDoS 로 뒤집힘 (라벨 오류 의심 덩어리가 결정 경계에 걸쳐 있기 때문, 12-6·12-10장)
  B. 피드백 기억(채택) : 분류기는 그대로 두고
                 - 공격 판정 건  -> '확인된 공격 표본'으로 기억. 새 플로우가 어떤 표본의 반경 안이면 그 이름으로 차단 후보
                   반경은 표본마다 '검증 정상 중 가장 가까운 것까지 거리의 절반' (정상이 반경 안에 들어오지 않게, 테스트는 안 봄)
                 - 정상 판정 건  -> kNN 정상 기준 표본에 추가 (비슷한 플로우가 다시 미지 의심으로 올라오지 않음)
                 기존 판정을 '덮어쓰는' 일이 없어(통과·미지 의심만 차단 후보로 올림) 알려진 공격·정상 판정이 바뀌지 않음
  kNN 기준선(임계값)은 검증 구간에서 정한 값을 유지

실행
  python retrain_v2.py --simulate
      순환 효과 실험 -> results_v2/exp7_feedback.json
      피드백 기간: 테스트 구간 라벨별 앞 10%(시간 순서) + 미학습 공격(Heartbleed·Infiltration) 각각 앞 절반
                  그 기간에 '미지 의심'으로 올라온 건만 분석가가 정답을 붙였다고 가정 (분석가는 올라온 것만 봄)
      평가 기간: 나머지. 반영 전 / A(가중치 1·100) / B 비교
  python retrain_v2.py [--feedback feedback/review_labels.jsonl] [--out models_v2_fb]
      대시보드에 쌓인 실제 피드백으로 B 방식 서버 모델을 만듦 (models_v2 는 건드리지 않음)
      서버 적용: MODELS_DIR=models_v2_fb uvicorn app:app --port 8000
"""
import argparse
import json
import os
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import v2lib as V
from train_v2 import decide, knn_score, transform

MODELS = "models_v2"


def load_base(models_dir=MODELS):
    with open(os.path.join(models_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    return (joblib.load(os.path.join(models_dir, "rf.joblib")), joblib.load(os.path.join(models_dir, "knn_scaler.joblib")),
            np.load(os.path.join(models_dir, "knn_ref.npy")), meta)


def clean_val_benign(d, rf):
    """검증 정상 중 라벨 오류 의심(PortScan 확신)을 뺀 것 - train_v2 와 같은 기준"""
    yva = V.to_class(d["y_va"])
    Xb = d["X_va"][yva == V.BENIGN]
    noisy = rf.predict_proba(Xb)[:, list(rf.classes_).index("PortScan")] >= 0.99
    return Xb[~noisy]


# ------------------------------------------------------------------ A. RF 재학습
def retrain_rf(d, ytr, fb_X, fb_y, weight, seed=42):
    X = np.vstack([d["X_tr"], fb_X.astype(np.float32)])
    y = np.concatenate([ytr.astype(object), np.asarray(fb_y, dtype=object)])
    w = np.concatenate([np.ones(len(ytr)), np.full(len(fb_y), float(weight))])
    return RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=seed).fit(X, y, sample_weight=w)


# ------------------------------------------------------------------ B. 피드백 기억
def build_memory(sc, R, fb_X, fb_y, Zval_benign):
    """정상 피드백 -> kNN 기준 표본 추가 / 공격 피드백 -> 표본 + 표본별 반경"""
    fb_y = np.asarray(fb_y, dtype=object)
    ben = fb_y == V.BENIGN
    R2 = np.vstack([R, transform(sc, fb_X[ben])]) if ben.any() else R
    M = transform(sc, fb_X[~ben]).astype(np.float64)
    if len(M):
        dmin = np.full(len(M), np.inf)
        for i in range(0, len(Zval_benign), 65536):                  # 검증 정상 중 가장 가까운 것까지 거리
            Z = Zval_benign[i:i + 65536].astype(np.float64)
            d2 = (M ** 2).sum(1)[:, None] - 2 * M @ Z.T + (Z ** 2).sum(1)[None, :]
            dmin = np.minimum(dmin, np.sqrt(np.maximum(d2, 0)).min(1))
        radius = dmin / 2
    else:
        radius = np.zeros(0)
    return R2, M.astype(np.float32), fb_y[~ben].astype(str), radius


def memory_match(Z, M, radius, chunk=65536):
    """각 행이 어떤 공격 표본의 반경 안이면 그 표본 번호, 아니면 -1"""
    out = np.full(len(Z), -1)
    if not len(M):
        return out
    M64 = M.astype(np.float64)
    for i in range(0, len(Z), chunk):
        z = Z[i:i + chunk].astype(np.float64)
        dist = np.sqrt(np.maximum((M64 ** 2).sum(1)[None, :] - 2 * z @ M64.T + (z ** 2).sum(1)[:, None], 0))
        j = dist.argmin(1)
        hit = dist[np.arange(len(z)), j] < radius[j]
        out[i:i + chunk][hit] = j[hit]
    return out


def act_of(rf, sc, R, knn_th, X, mem=None):
    """판정 + 표시 클래스. mem=(M, labels, radius) 이면 통과·미지 의심 중 기억 반경 안인 것을 차단 후보로 올림"""
    P = rf.predict_proba(X)
    cls = np.array(rf.classes_)
    Z = transform(sc, X)
    act = decide(1 - P[:, list(cls).index(V.BENIGN)], knn_score(Z, R), knn_th)
    pred = cls[P.argmax(1)].astype(object)
    if mem is not None and len(mem[0]):
        j = memory_match(Z, mem[0], mem[2])
        up = (j >= 0) & np.isin(act, ["ALLOW", "REVIEW"])
        act[up] = "BLOCK"
        pred[up] = mem[1][j[up]]
    return act, pred


def summarize(act, pred, y_orig):
    atk = y_orig != V.BENIGN
    alarm = np.isin(act[~atk], ["ALERT", "BLOCK"])
    out = {"n_benign": int((~atk).sum()), "n_attack": int(atk.sum()),
           "detection_rate_any": float((act[atk] != "ALLOW").mean()),
           "benign_review_n": int((act[~atk] == "REVIEW").sum()),
           "benign_review_rate": float((act[~atk] == "REVIEW").mean()),
           "benign_block_n": int((act[~atk] == "BLOCK").sum()),
           "benign_alert_or_block_n": int(alarm.sum()),
           "benign_alarm_pred_class": {k: int(v) for k, v in pd.Series(pred[~atk][alarm]).value_counts().items()}}
    for l in V.UNSEEN:
        m = y_orig == l
        if m.any():
            out[l] = {"n": int(m.sum()), **{a: int((act[m] == a).sum()) for a in ["ALLOW", "ALERT", "BLOCK", "REVIEW"]},
                      "named_correctly": int((pred[m] == l).sum())}
    return out


def per_attack(act, y_orig):
    return {l: float((act[y_orig == l] != "ALLOW").mean()) for l in pd.unique(y_orig) if l != V.BENIGN}


def simulate(seed=42):
    t0 = time.time()
    d = V.load()
    ytr = V.to_class(d["y_tr"])
    rf0, sc, R0, meta = load_base()
    knn_th = meta["thresholds"]["knn"]

    # 피드백 기간 / 평가 기간: 라벨마다 시간 순서 앞부분을 피드백 기간으로
    # (테스트 구간은 라벨별로 잘라 이어 붙인 것이라 전체의 '앞 10%' 를 자르면 DoS·무차별 대입만 들어감)
    def head_mask(y, frac):
        m = np.zeros(len(y), bool)
        for l in pd.unique(y):
            idx = np.where(y == l)[0]
            m[idx[: int(np.ceil(len(idx) * frac))]] = True
        return m
    fb_te, fb_un = head_mask(d["y_te"], 0.1), head_mask(d["y_un"], 0.5)
    X_fb_all = np.vstack([d["X_te"][fb_te], d["X_un"][fb_un]])
    y_fb_all = np.concatenate([d["y_te"][fb_te], d["y_un"][fb_un]])
    X_ev = np.vstack([d["X_te"][~fb_te], d["X_un"][~fb_un]])
    y_ev = np.concatenate([d["y_te"][~fb_te], d["y_un"][~fb_un]])

    # 피드백 기간에 기존 모델이 '미지 의심'으로 올린 것만 분석가가 본다
    act_fb, _ = act_of(rf0, sc, R0, knn_th, X_fb_all)
    rev = act_fb == "REVIEW"
    fb_X, fb_y = X_fb_all[rev], V.to_class(y_fb_all[rev])      # 분석가가 붙인 정답 = 실제 라벨
    fb_counts = {k: int(v) for k, v in pd.Series(fb_y).value_counts().items()}
    print(f"피드백 기간 {len(y_fb_all):,}건 중 미지 의심 {rev.sum()}건을 분석가가 판정 -> {fb_counts}")

    variants = {}
    a, p = act_of(rf0, sc, R0, knn_th, X_ev)
    variants["before"] = (a, p, {})
    for w in [1, 100]:                                          # A. RF 재학습
        rf1 = retrain_rf(d, ytr, fb_X, fb_y, w, seed)
        ben = fb_y == V.BENIGN
        R1 = np.vstack([R0, transform(sc, fb_X[ben])])
        a, p = act_of(rf1, sc, R1, knn_th, X_ev)
        variants[f"A_retrain_w{w}"] = (a, p, {})
    Zvb = transform(sc, clean_val_benign(d, rf0))               # B. 피드백 기억
    R2, M, ML, rad = build_memory(sc, R0, fb_X, fb_y, Zvb)
    a, p = act_of(rf0, sc, R2, knn_th, X_ev, (M, ML, rad))
    variants["B_memory"] = (a, p, {"exemplars": int(len(M)), "radius_median": float(np.median(rad)) if len(rad) else None,
                                   "radius_vs_knn_threshold": float(np.median(rad) / knn_th) if len(rad) else None,
                                   "knn_ref": int(len(R2))})

    res = {"knn_threshold_kept": knn_th, "feedback_period_rows": int(len(y_fb_all)), "feedback_reviewed": int(rev.sum()),
           "feedback_labels": fb_counts, "eval_rows": int(len(y_ev)), "variants": {}}
    base_pa = per_attack(variants["before"][0], y_ev)
    print(f"\n평가 기간 {len(y_ev):,}건")
    print(f"{'방식':<16}{'탐지율':>8}{'정상 미지의심':>12}{'정상 경보·차단':>14}{'(차단후보)':>10}   Heartbleed      Infiltration")
    for name, (a, p, extra) in variants.items():
        s = summarize(a, p, y_ev)
        pa = per_attack(a, y_ev)
        s["per_attack_flagged"] = pa
        s["max_known_attack_drop_pp"] = float(max(base_pa[l] - pa[l] for l in pa if l not in V.UNSEEN) * 100)
        res["variants"][name] = {**s, **extra}
        hb, inf = s["Heartbleed"], s["Infiltration"]
        print(f"{name:<16}{s['detection_rate_any']*100:7.2f}%{s['benign_review_n']:>12,}{s['benign_alert_or_block_n']:>14,}"
              f"{s['benign_block_n']:>10,}   차단{hb['BLOCK']}·경보{hb['ALERT']}·의심{hb['REVIEW']}/{hb['n']}"
              f"   차단{inf['BLOCK']}·경보{inf['ALERT']}·의심{inf['REVIEW']}/{inf['n']}")
    for name, v in res["variants"].items():
        print(f"  {name}: 정상 경보의 예측 클래스 {v['benign_alarm_pred_class']}, 알려진 공격 조치율 최대 하락 {v['max_known_attack_drop_pp']:.2f}%p")
    res["secs"] = round(time.time() - t0)
    V.save_json(res, "results_v2/exp7_feedback.json")
    print(f"({res['secs']}초)")


def apply(feedback_path, out_dir):
    """대시보드에 쌓인 실제 피드백으로 B(피드백 기억) 방식 서버 모델 만들기"""
    if not os.path.exists(feedback_path):
        raise FileNotFoundError(f"{feedback_path} 가 없습니다. 대시보드 '미지 의심' 카드에서 판정을 먼저 남기세요.")
    rows = [json.loads(l) for l in open(feedback_path, encoding="utf-8") if l.strip()]
    rf0, sc, R0, meta = load_base()
    rows = [r for r in rows if len(r.get("features", [])) == len(meta["feature_names"])]
    if not rows:
        raise ValueError("쓸 수 있는 피드백이 없습니다")
    fb_X = np.array([r["features"] for r in rows], dtype=np.float64)
    fb_y = [V.BENIGN if r["verdict"] == "benign" else (r.get("label") or "UNKNOWN_ATTACK") for r in rows]
    print(f"피드백 {len(rows)}건: {pd.Series(fb_y).value_counts().to_dict()}")

    d = V.load()
    R2, M, ML, rad = build_memory(sc, R0, fb_X, fb_y, transform(sc, clean_val_benign(d, rf0)))
    os.makedirs(out_dir, exist_ok=True)
    for f in ["rf.joblib", "knn_scaler.joblib", "test_samples.csv"]:
        shutil.copy(os.path.join(MODELS, f), os.path.join(out_dir, f))
    np.save(os.path.join(out_dir, "knn_ref.npy"), R2)
    np.savez(os.path.join(out_dir, "feedback_memory.npz"), M=M, labels=ML, radius=rad)
    meta.update(anomaly=f"kNN 거리 (k={meta['thresholds']['knn_k']}, 정상 기준 {len(R2):,}개 = 원래 {len(R0):,} + 정상 피드백)",
                feedback_memory={"n_feedback": len(rows), "attack_exemplars": int(len(M)),
                                 "labels": sorted(set(ML.tolist())), "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    V.save_json(meta, os.path.join(out_dir, "meta.json"))
    print(f"저장: {out_dir}/  공격 표본 {len(M)}개 {sorted(set(ML.tolist()))}, 반경 {np.round(rad, 2).tolist()}, "
          f"kNN 기준 표본 {len(R0)} -> {len(R2)}")
    print(f"서버 적용: MODELS_DIR={out_dir} uvicorn app:app --port 8000")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--feedback", default=os.path.join("feedback", "review_labels.jsonl"))
    ap.add_argument("--out", default="models_v2_fb")
    a = ap.parse_args()
    simulate() if a.simulate else apply(a.feedback, a.out)
