"""
v2 실험 공통 모듈 - 전체 공격 15종으로 넓힌 IDS 실험 (prep / 분류 / 이상 탐지 / 미지 공격 / 하이브리드 공통)

v1(train.py)과 다른 점
- 대상: 5종 -> 원본 라벨 15종 전체. 웹 공격 3종은 플로우 피처로 거의 구분되지 않아 'Web Attack' 하나로 묶음
- 희귀 공격 Heartbleed(11건)·Infiltration(36건)은 학습에 쓰기엔 너무 적음 -> 학습·검증에서 완전히 빼고
  '본 적 없는 공격(UNSEEN)' 평가에만 사용 (이상 탐지가 필요한 이유를 보여 주는 실험 재료)
- 분할 순서: v1 은 클래스당 표본을 먼저 줄이고 나눴지만, v2 는 원본 라벨별 시간 순서로 먼저 나눈 뒤(학습 70 / 검증 10 / 테스트 20)
  '학습 구간에서만' 표본을 줄임 -> 테스트는 실제 비율(정상 약 87%) 전체 그대로
- 검증 구간: 임계값(이상 점수 기준선, 하이브리드 판정 기준)은 검증 구간으로만 정하고 테스트는 마지막에 한 번만 봄
"""
import json
import os
import time

import numpy as np
import pandas as pd

BENIGN = "BENIGN"
UNSEEN = ["Heartbleed", "Infiltration"]          # 학습에 넣지 않는 희귀 공격 (미지 공격 평가용)
WEB = "Web Attack"
CLASSES = [BENIGN, "DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest", "DDoS", "PortScan",
           "FTP-Patator", "SSH-Patator", "Bot", WEB]
# 공격 계열 (미지 공격 실험에서 '계열 하나를 통째로 빼고 학습'할 때 사용)
FAMILY = {"DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS slowloris": "DoS", "DoS Slowhttptest": "DoS",
          "DDoS": "DDoS", "PortScan": "PortScan", "FTP-Patator": "BruteForce", "SSH-Patator": "BruteForce",
          "Bot": "Bot", WEB: "WebAttack"}
CACHE = os.path.join("cache", "v2_split.npz")


def to_class(orig):
    """원본 라벨 -> 학습 클래스 (웹 공격 3종 -> 'Web Attack')"""
    orig = np.asarray(orig, dtype=object)
    return np.where(pd.Series(orig).str.startswith("Web Attack").values, WEB, orig)


# =====================================================================
# 전처리: 부호 보존 로그 변환 + 표준화 + 클립
# =====================================================================
class Preproc:
    """네트워크 플로우 피처는 0 ~ 수억(바이트/초)까지 범위가 극단적이고 오른쪽 꼬리가 매우 김.
    sign(x)*log1p(|x|) 로 눌러 주면 '몇 배 차이'가 '몇 칸 차이'가 되어 거리·오차 기반 모델(오토인코더, LR, MLP)이 안정됨.
    (트리 모델은 순서만 보므로 로그 변환 여부와 무관)"""

    def __init__(self, log=True, clip=10.0):
        self.log, self.clip = log, clip

    def _log(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.log1p(np.abs(X)) if self.log else X

    def fit(self, X):
        Z = self._log(X)
        self.mean_ = Z.mean(axis=0)
        self.std_ = Z.std(axis=0)
        self.std_[self.std_ < 1e-12] = 1.0               # 값이 하나뿐인 피처(분산 0)는 나누지 않음
        return self

    def transform(self, X):
        Z = (self._log(X) - self.mean_) / self.std_
        return np.clip(Z, -self.clip, self.clip).astype(np.float32)


# =====================================================================
# 데이터 준비 (한 번 만들어 cache/ 에 저장)
# =====================================================================
def prepare(csv_path="data/cic_ids2017_all.csv", cap_train=100_000, cap_benign=300_000, seed=42):
    t0 = time.time()
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()
    feats = [c for c in df.columns if c != "Label" and pd.api.types.is_numeric_dtype(df[c])]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan)
    info = {"rows_raw": len(df)}
    df = df.dropna(subset=feats)
    info["rows_after_dropna"] = len(df)
    df = df.drop_duplicates(subset=feats + ["Label"])              # 기록 순서 유지
    info["rows_after_dedup"] = len(df)
    lab = df["Label"].to_numpy(dtype=str)            # pandas 3 문자열 열은 객체 배열이 될 수 있어 고정 길이 문자열로 변환
    X = df[feats].to_numpy(dtype=np.float32)
    del df

    rng = np.random.RandomState(seed)
    tr, va, te, unseen = [], [], [], []
    for l in pd.unique(lab):
        idx = np.where(lab == l)[0]                                # 기록(시간) 순서
        if l in UNSEEN:
            unseen.append(idx)
            continue
        a, b = int(len(idx) * 0.7), int(len(idx) * 0.8)
        t = idx[:a]
        cap = cap_benign if l == BENIGN else cap_train
        if len(t) > cap:                                           # 학습 구간에서만 표본 축소
            t = np.sort(rng.choice(t, cap, replace=False))
        tr.append(t); va.append(idx[a:b]); te.append(idx[b:])
    cat = lambda parts: np.sort(np.concatenate(parts))
    tr, va, te, unseen = cat(tr), cat(va), cat(te), cat(unseen)
    os.makedirs("cache", exist_ok=True)
    np.savez(CACHE, X_tr=X[tr], y_tr=lab[tr].astype(str), X_va=X[va], y_va=lab[va].astype(str),
             X_te=X[te], y_te=lab[te].astype(str), X_un=X[unseen], y_un=lab[unseen].astype(str),
             feats=np.array(feats, dtype=str))
    info.update(n_train=len(tr), n_val=len(va), n_test=len(te), n_unseen=len(unseen), secs=round(time.time() - t0))
    for name, ids in [("train", tr), ("val", va), ("test", te), ("unseen", unseen)]:
        info[f"counts_{name}"] = pd.Series(lab[ids]).value_counts().to_dict()
    with open(os.path.join("cache", "v2_split_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2, default=int)
    return info


def load():
    if not os.path.exists(CACHE):
        print("캐시가 없어 데이터 준비부터 합니다 (몇 분 걸림)...")
        prepare()
    d = np.load(CACHE, allow_pickle=False)
    return {k: d[k] for k in d.files}


# =====================================================================
# 평가
# =====================================================================
def ids_metrics(y_true_cls, y_pred_cls):
    """IDS 관점 지표 (공격 유형이 틀려도 '공격이라고 울렸으면' 탐지로 침)
    - 탐지율(DR): 실제 공격 중 경보가 울린 비율
    - 오탐률(FPR): 실제 정상 중 경보가 울린 비율
    - 경보 정밀도: 울린 경보 중 진짜 공격 비율 (관제 요원이 체감하는 '헛경보' 정도)"""
    atk_t = np.asarray(y_true_cls) != BENIGN
    atk_p = np.asarray(y_pred_cls) != BENIGN
    tp, fp = int((atk_t & atk_p).sum()), int((~atk_t & atk_p).sum())
    fn, tn = int((atk_t & ~atk_p).sum()), int((~atk_t & ~atk_p).sum())
    return {"detection_rate": tp / max(tp + fn, 1), "fpr": fp / max(fp + tn, 1),
            "alarm_precision": tp / max(tp + fp, 1), "false_alarms": fp, "missed": fn}


def class_report(y_true, y_pred, classes):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    per = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
           for i, c in enumerate(classes)}
    return {"macro_f1": float(np.mean(f)), "macro_precision": float(np.mean(p)), "macro_recall": float(np.mean(r)),
            "per_class": per}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
