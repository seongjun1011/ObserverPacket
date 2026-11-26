"""
공통 모듈 - 학습(train.py)과 서빙(app.py)이 '같은' 전처리·모델·위험도 계산을 쓰도록 한 곳에 모았습니다.
학습과 서버의 전처리가 다르면 '학습 때는 잘 맞는데 서버에서는 틀리는' 문제가 생기기 때문입니다.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET_LABELS = ["BENIGN", "DDoS", "PortScan", "FTP-Patator", "SSH-Patator"]
BENIGN = "BENIGN"
CLIP = 10.0   # 표준화한 뒤 값을 ±10 으로 제한: 극단값(예: Flow Bytes/s)이 오토인코더 오차를 폭주시키는 것을 막음


# =====================================================================
# 모델
# =====================================================================
class TrafficAutoencoder(nn.Module):
    """정상(BENIGN) 트래픽만 학습한 오토인코더: 복원 오차(MSE)가 클수록 '정상과 다른' 트래픽"""

    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(),
                                     nn.Linear(32, 16), nn.ReLU(),
                                     nn.Linear(16, 8))
        self.decoder = nn.Sequential(nn.Linear(8, 16), nn.ReLU(),
                                     nn.Linear(16, 32), nn.ReLU(),
                                     nn.Linear(32, input_dim))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class TrafficMLP(nn.Module):
    """공격 유형 분류용 MLP (Random Forest 와 비교하기 위한 신경망 모델)"""

    def __init__(self, input_dim: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(128, 64), nn.ReLU(),
                                 nn.Linear(64, n_classes))

    def forward(self, x):
        return self.net(x)


# =====================================================================
# 데이터 불러오기 / 정제 / 분할 / 스케일링
# =====================================================================
def load_dataset(csv_path, labels=None, max_per_class=0, seed=42):
    """병합된 CIC-IDS2017 CSV -> (특성 DataFrame, 라벨 Series, 정제 요약).
    정제: 열 이름 공백 제거, 숫자 열만 사용, inf/NaN 행 제거, 완전 중복 행 제거.
    (중복 행이 학습/테스트에 나뉘어 들어가면 같은 샘플을 '외워서' 맞히게 되므로 제거)"""
    labels = labels or TARGET_LABELS
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()
    if "Label" not in df.columns:
        raise KeyError(f"'Label' 열이 없습니다. 현재 열: {list(df.columns)[:10]} ...")
    info = {"rows_raw": int(len(df))}
    df["Label"] = df["Label"].astype(str).str.strip()
    df = df[df["Label"].isin(labels)]
    info["rows_target_labels"] = int(len(df))
    feature_cols = [c for c in df.columns if c != "Label" and pd.api.types.is_numeric_dtype(df[c])]
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols)
    info["rows_after_dropna"] = int(len(df))
    df = df.drop_duplicates(subset=feature_cols + ["Label"])      # 첫 번째 행을 남기므로 기록 순서는 유지됨
    info["rows_after_dedup"] = int(len(df))
    if max_per_class and max_per_class > 0:                       # 클래스당 상한(학습 시간/메모리 절약), 기록 순서 유지
        rng = np.random.RandomState(seed)
        keep = []
        for lab in labels:
            idx = np.where(df["Label"].values == lab)[0]
            if len(idx) > max_per_class:
                idx = np.sort(rng.choice(idx, max_per_class, replace=False))
            keep.append(idx)
        df = df.iloc[np.sort(np.concatenate(keep))]
    info["counts"] = {lab: int((df["Label"] == lab).sum()) for lab in labels}
    present = [lab for lab in labels if info["counts"][lab] > 0]
    if len(present) < len(labels):
        raise ValueError(f"데이터에 없는 클래스가 있습니다: {[l for l in labels if l not in present]}")
    return df[feature_cols].astype(np.float32).reset_index(drop=True), df["Label"].reset_index(drop=True), info


def split_data(y, scheme="random", test_size=0.2, seed=42):
    """학습/테스트 인덱스 분할.
    random: 층화 무작위 분할 (같은 공격 세션의 플로우가 양쪽에 섞여 성능이 부풀 수 있음)
    block : 클래스별로 기록 순서상 앞 80%=학습, 뒤 20%=테스트 (시간 순서 블록 분할, 더 엄격한 평가)"""
    y = np.asarray(y)
    if scheme == "random":
        tr, te = train_test_split(np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y)
    elif scheme == "block":
        tr_parts, te_parts = [], []
        for lab in np.unique(y):
            idx = np.where(y == lab)[0]
            cut = int(len(idx) * (1 - test_size))
            tr_parts.append(idx[:cut])
            te_parts.append(idx[cut:])
        tr, te = np.concatenate(tr_parts), np.concatenate(te_parts)
    else:
        raise ValueError("scheme 은 random 또는 block 이어야 합니다")
    return np.sort(tr), np.sort(te)


def fit_scaler(X_train):
    return StandardScaler().fit(np.asarray(X_train, dtype=np.float64))


def transform(scaler, arr):
    """표준화 + ±CLIP 제한. 학습과 서버가 반드시 이 함수 하나만 사용"""
    z = scaler.transform(np.asarray(arr, dtype=np.float64))
    return np.clip(z, -CLIP, CLIP).astype(np.float32)


# =====================================================================
# 위험도 점수 / 탐지 근거
# =====================================================================
def compute_risk(attack_type, confidence, mse, threshold):
    """위험도(0~100)와 등급.
    - 오토인코더 오차가 '정상 기준값(threshold, 정상 학습 데이터 95백분위)'의 3배면 100점이 되도록 환산
    - 공격으로 분류됐으면 max(이상 점수, 분류 신뢰도), 정상으로 분류됐으면 이상 점수를 35점 이하로 제한"""
    raw = min(100.0, mse / (max(threshold, 1e-12) * 3.0) * 100.0)
    if attack_type != BENIGN:
        risk = max(raw, confidence * 100.0)
    else:
        risk = min(raw, 35.0)
    risk = round(float(risk), 1)
    severity = "SAFE" if risk < 40 else ("WARNING" if risk < 75 else "CRITICAL")
    return risk, severity


def top_features(z_row, importances, names, k=3):
    """탐지 근거 후보 상위 k개 = (RF 전역 중요도) x (이 플로우의 표준화 편차 |z|).
    ※ 정확한 개별 기여도(SHAP 등)가 아니라 '중요한 피처가 평소와 얼마나 달랐는가'를 보여주는 간이 지표"""
    score = np.asarray(importances) * np.abs(z_row)
    idx = np.argsort(score)[::-1][:k]
    return [{"feature": names[i], "z": round(float(z_row[i]), 2), "importance": round(float(importances[i]), 3)}
            for i in idx]


# =====================================================================
# 산출물 저장/불러오기
# =====================================================================
def save_meta(models_dir, meta):
    with open(os.path.join(models_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_artifacts(models_dir):
    need = ["scaler.joblib", "rf_classifier.joblib", "autoencoder.pt", "meta.json"]
    missing = [n for n in need if not os.path.exists(os.path.join(models_dir, n))]
    if missing:
        raise FileNotFoundError(f"'{models_dir}' 폴더에 {missing} 가 없습니다. 먼저 python train.py 를 실행하세요.")
    with open(os.path.join(models_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    scaler = joblib.load(os.path.join(models_dir, "scaler.joblib"))
    rf = joblib.load(os.path.join(models_dir, "rf_classifier.joblib"))
    rf.n_jobs = 1                                           # 요청 1건 추론에는 병렬화 오버헤드가 오히려 느림
    ckpt = torch.load(os.path.join(models_dir, "autoencoder.pt"), map_location="cpu", weights_only=True)
    ae = TrafficAutoencoder(ckpt["input_dim"])
    ae.load_state_dict(ckpt["state_dict"])
    ae.eval()
    mlp = None                                              # MLP 는 선택 사항 (예전 학습 결과에는 없을 수 있음)
    mlp_path = os.path.join(models_dir, "mlp_classifier.pt")
    if os.path.exists(mlp_path):
        mk = torch.load(mlp_path, map_location="cpu", weights_only=True)
        mlp = TrafficMLP(mk["input_dim"], mk["n_classes"])
        mlp.load_state_dict(mk["state_dict"])
        mlp.eval()
    return {"scaler": scaler, "rf": rf, "mlp": mlp, "ae": ae, "meta": meta, "ae_threshold": float(ckpt["threshold"])}


# =====================================================================
# 1건 추론용 빠른 Random Forest (서버 지연 단축)
# =====================================================================
class FastForest:
    """학습된 sklearn RandomForestClassifier 의 트리 배열을 꺼내 '1행'을 직접 순회해 확률을 계산.
    결과는 rf.predict_proba 와 같음 (load 시 검증). sklearn 은 1행이라도 트리마다 입력 검증·병렬 처리 준비를 반복해
    50그루면 수 ms 가 드는데, 깊이 10 트리를 따라 내려가는 실제 계산은 트리당 비교 10번뿐이라 이 오버헤드를 없앤 것"""

    def __init__(self, rf):
        self.classes_ = rf.classes_
        self.trees = []
        for est in rf.estimators_:
            t = est.tree_
            v = t.value[:, 0, :].astype(np.float64)
            v = v / np.maximum(v.sum(axis=1, keepdims=True), 1e-12)       # 잎의 클래스 비율 (sklearn predict_proba 와 동일)
            self.trees.append((t.children_left.tolist(), t.children_right.tolist(), t.feature.tolist(),
                               t.threshold.tolist(), v))

    def predict_proba_one(self, x):
        x = np.asarray(x, dtype=np.float32).ravel().tolist()               # sklearn 과 같은 float32 비교
        acc = None
        for left, right, feat, thr, val in self.trees:
            n = 0
            while left[n] != -1:
                n = left[n] if x[feat[n]] <= thr[n] else right[n]
            acc = val[n].copy() if acc is None else acc + val[n]
        return acc / len(self.trees)
