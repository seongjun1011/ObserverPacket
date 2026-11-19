"""
FastAPI 실시간 추론 서버 + 관제 대시보드

  POST /api/predict        플로우 1건을 받아 공격 유형·신뢰도·위험도·탐지 근거를 반환
  GET  /api/dashboard-data 대시보드가 1초마다 가져가는 집계(공격 유형별 건수, 최근 로그, 위험도 추이, 통계)
  GET  /api/model-info     로드된 모델 정보 (클래스, 피처 수, 오토인코더 기준값, 분할 방식)
  GET  /healthz            상태 확인 (Docker healthcheck 용)
  GET  /                   관제 대시보드 화면

실행: uvicorn app:app --host 0.0.0.0 --port 8000
"""
import os
import threading
import time
from collections import deque
from typing import Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import ids_core as core

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# 기본 모델 = 시간 순서 블록 분할로 학습한 모델. 무작위 분할 모델은 같은 세션의 비슷한 플로우를 외워 시연 점수가 부풀 수 있음
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models_block"))

app = FastAPI(title="AI Network IDS Dashboard")
torch.set_num_threads(1)

art = core.load_artifacts(MODELS_DIR)                       # 모델이 없으면 여기서 친절한 오류 메시지로 중단
scaler, rf, mlp, ae, meta = art["scaler"], art["rf"], art["mlp"], art["ae"], art["meta"]
# 공격 유형 분류기 선택 (기본: 경량 Random Forest = 50그루, 깊이 10)
# - 트레이드오프 실험(tradeoff.py): 트리 수를 줄여도 F1 은 거의 그대로, 지연은 트리 수에 비례 -> 50그루로 목표 10ms 충족
# - 시드 반복 실험(seed_summary.py): MLP 는 빠르지만 시드마다 성능이 크게 흔들려(표준편차 약 1%p) RF 가 더 안정적
# - 대시보드 '탐지 근거'가 RF 피처 중요도로 계산되므로, 판정도 RF 가 해야 근거와 판정이 같은 모델에서 나옴
# CLASSIFIER=mlp 로 MLP 를 고를 수 있음 (MLP 파일이 없으면 자동으로 RF 사용)
CLASSIFIER = os.environ.get("CLASSIFIER", "rf").lower()
if CLASSIFIER not in ("mlp", "rf"):
    raise ValueError("CLASSIFIER 는 mlp 또는 rf 여야 합니다")
if CLASSIFIER == "mlp" and mlp is None:
    CLASSIFIER = "rf"
ae_threshold = art["ae_threshold"]
classes: List[str] = meta["classes"]
feature_names: List[str] = meta["feature_names"]
importances = np.asarray(meta["rf_importances"])

# 동시 요청에서 공유 상태가 꼬이지 않도록 잠금 사용
lock = threading.Lock()
recent_logs = deque(maxlen=50)
risk_history = deque(maxlen=60)
attack_counts: Dict[str, int] = {c: 0 for c in classes}
stats = {"total": 0, "latency_sum": 0.0, "labeled": 0, "correct": 0}
severity_counts: Dict[str, int] = {"SAFE": 0, "WARNING": 0, "CRITICAL": 0}
STARTED_AT = time.time()


class PacketFlowRequest(BaseModel):
    src_ip: str = Field(max_length=64)
    dst_ip: str = Field(max_length=64)
    dst_port: int
    features: List[float]
    true_label: Optional[str] = None      # 시뮬레이터가 보내는 정답(시연용): 서버 추론에는 쓰지 않고 정확도 집계에만 사용


@app.post("/api/predict")
def predict_traffic(req: PacketFlowRequest):
    if len(req.features) != len(feature_names):
        raise HTTPException(422, f"features 길이는 {len(feature_names)} 이어야 합니다 (받은 길이 {len(req.features)})")
    arr = np.asarray(req.features, dtype=np.float64).reshape(1, -1)
    if not np.isfinite(arr).all():
        raise HTTPException(422, "features 에 NaN/Inf 가 있습니다")
    return infer(arr, req.src_ip, req.dst_ip, req.dst_port, req.true_label)


def infer(arr, src_ip, dst_ip, dst_port, true_label=None, source="simulator"):
    """플로우 1건 추론 + 집계 반영. /api/predict 와 시연용 공격 주입이 같은 경로를 쓴다"""
    t0 = time.perf_counter()
    z = core.transform(scaler, arr)                                          # 학습과 동일한 전처리
    with torch.no_grad():
        x = torch.from_numpy(z)
        if CLASSIFIER == "mlp":                                              # 1) 공격 유형 분류 (MLP: 출력 -> softmax 확률)
            probs = torch.softmax(mlp(x), dim=1)[0].numpy()
            k = int(np.argmax(probs))
            attack_type = classes[k]
        else:                                                                #    (RF: 트리 다수결 비율 = 확률)
            probs = rf.predict_proba(z)[0]
            k = int(np.argmax(probs))
            attack_type = classes[int(rf.classes_[k])]
        confidence = float(probs[k])
        mse = float(torch.mean((ae(x) - x) ** 2).item())                     # 2) 오토인코더 복원 오차 -> 이상 점수
    risk_score, severity = core.compute_risk(attack_type, confidence, mse, ae_threshold)
    why = core.top_features(z[0], importances, feature_names) if attack_type != core.BENIGN else []
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)                 # 서버 내부 추론 지연(네트워크 제외)

    record = {
        "timestamp": time.strftime("%H:%M:%S"), "src_ip": src_ip, "dst_ip": dst_ip, "dst_port": dst_port,
        "attack_type": attack_type, "confidence": round(confidence * 100, 1), "risk_score": risk_score,
        "severity": severity, "latency_ms": latency_ms, "top_features": why,
        "true_label": true_label, "source": source,
        "correct": None if true_label is None else (true_label == attack_type),
    }
    with lock:
        attack_counts[attack_type] = attack_counts.get(attack_type, 0) + 1
        recent_logs.appendleft(record)
        risk_history.append(risk_score)
        severity_counts[severity] = severity_counts.get(severity, 0) + 1
        stats["total"] += 1
        stats["latency_sum"] += latency_ms
        if true_label is not None:
            stats["labeled"] += 1
            stats["correct"] += int(record["correct"])
    return record


# ---------------------------------------------------------------------------------------------
# 시연용 공격 주입: 대시보드 버튼 -> 서버가 '테스트 구간'의 해당 공격 플로우를 한 공격자 IP 로 몰아서 흘려 보냄
# (학습에 쓰지 않은 실제 CIC-IDS2017 플로우를 재생하는 것이며, 실제 네트워크에 패킷을 보내지 않음)
# ---------------------------------------------------------------------------------------------
ATTACKER_IP = "203.0.113.66"                 # 문서·예시용으로 예약된 주소 대역(TEST-NET-3), 실제 호스트가 아님
VICTIM_IP = "10.0.0.5"
_samples = None
injection = {"attack": None, "total": 0, "done": 0}


def _load_samples():
    global _samples
    if _samples is None:
        import pandas as pd
        path = os.path.join(MODELS_DIR, "test_samples.csv")
        if not os.path.exists(path):
            raise HTTPException(503, f"{path} 가 없습니다. train.py 를 먼저 실행하세요.")
        _samples = pd.read_csv(path)
    return _samples


class InjectRequest(BaseModel):
    attack: str
    count: int = Field(default=40, ge=1, le=300)
    rate: float = Field(default=8.0, gt=0, le=50)          # 초당 건수


def _run_injection(rows, attack, rate):
    feat_cols = [c for c in rows.columns if c != "Label"]
    for _, row in rows.iterrows():
        arr = row[feat_cols].to_numpy(dtype=np.float64).reshape(1, -1)
        port = int(row["Destination Port"]) if "Destination Port" in row else 0
        infer(arr, ATTACKER_IP, VICTIM_IP, port, true_label=attack, source="inject")
        with lock:
            injection["done"] += 1
        time.sleep(1.0 / rate)
    with lock:
        injection["attack"] = None


@app.post("/api/demo/inject")
def demo_inject(req: InjectRequest):
    if req.attack not in classes or req.attack == core.BENIGN:
        raise HTTPException(422, f"attack 은 {[c for c in classes if c != core.BENIGN]} 중 하나여야 합니다")
    df = _load_samples()
    pool = df[df["Label"] == req.attack]
    if pool.empty:
        raise HTTPException(503, f"테스트 샘플에 {req.attack} 가 없습니다")
    with lock:
        if injection["attack"] is not None:
            raise HTTPException(409, f"이미 {injection['attack']} 주입이 진행 중입니다")
        injection.update(attack=req.attack, total=req.count, done=0)
    rows = pool.sample(n=req.count, replace=len(pool) < req.count)
    threading.Thread(target=_run_injection, args=(rows, req.attack, req.rate), daemon=True).start()
    return {"started": req.attack, "count": req.count, "attacker_ip": ATTACKER_IP}


@app.get("/api/dashboard-data")
def dashboard_data():
    with lock:
        total = stats["total"]
        return {
            "injection": dict(injection),
            "counts": dict(attack_counts),
            "severity_counts": dict(severity_counts),
            "uptime_s": int(time.time() - STARTED_AT),
            "logs": list(recent_logs),
            "risk_history": list(risk_history),
            "stats": {
                "total": total,
                "avg_latency_ms": round(stats["latency_sum"] / total, 2) if total else None,
                "labeled": stats["labeled"],
                "accuracy_pct": round(stats["correct"] / stats["labeled"] * 100, 1) if stats["labeled"] else None,
            },
        }


@app.get("/api/model-info")
def model_info():
    return {"classes": classes, "n_features": len(feature_names), "ae_threshold": ae_threshold,
            "classifier": "MLP" if CLASSIFIER == "mlp" else f"Random Forest ({len(rf.estimators_)}그루·깊이 {rf.max_depth})", "models_dir": os.path.basename(MODELS_DIR),
            "split": meta.get("split"), "data_file": meta.get("data_file"), "trained_at": meta.get("trained_at"),
            "n_train": meta.get("n_train"), "n_test": meta.get("n_test")}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/")
def dashboard_ui():
    return FileResponse(os.path.join(BASE_DIR, "static", "dashboard.html"))
