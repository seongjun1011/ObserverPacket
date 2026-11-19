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
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models"))

app = FastAPI(title="AI Network IDS Dashboard")
torch.set_num_threads(1)

art = core.load_artifacts(MODELS_DIR)                       # 모델이 없으면 여기서 친절한 오류 메시지로 중단
scaler, rf, ae, meta = art["scaler"], art["rf"], art["ae"], art["meta"]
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

    t0 = time.perf_counter()
    z = core.transform(scaler, arr)                                          # 학습과 동일한 전처리
    probs = rf.predict_proba(z)[0]                                           # 1) Random Forest 공격 유형 분류
    k = int(np.argmax(probs))
    attack_type = classes[int(rf.classes_[k])]
    confidence = float(probs[k])
    with torch.no_grad():                                                    # 2) 오토인코더 복원 오차 -> 이상 점수
        x = torch.from_numpy(z)
        mse = float(torch.mean((ae(x) - x) ** 2).item())
    risk_score, severity = core.compute_risk(attack_type, confidence, mse, ae_threshold)
    why = core.top_features(z[0], importances, feature_names) if attack_type != core.BENIGN else []
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)                 # 서버 내부 추론 지연(네트워크 제외)

    record = {
        "timestamp": time.strftime("%H:%M:%S"), "src_ip": req.src_ip, "dst_ip": req.dst_ip, "dst_port": req.dst_port,
        "attack_type": attack_type, "confidence": round(confidence * 100, 1), "risk_score": risk_score,
        "severity": severity, "latency_ms": latency_ms, "top_features": why,
        "true_label": req.true_label,
        "correct": None if req.true_label is None else (req.true_label == attack_type),
    }
    with lock:
        attack_counts[attack_type] = attack_counts.get(attack_type, 0) + 1
        recent_logs.appendleft(record)
        risk_history.append(risk_score)
        severity_counts[severity] = severity_counts.get(severity, 0) + 1
        stats["total"] += 1
        stats["latency_sum"] += latency_ms
        if req.true_label is not None:
            stats["labeled"] += 1
            stats["correct"] += int(record["correct"])
    return record


@app.get("/api/dashboard-data")
def dashboard_data():
    with lock:
        total = stats["total"]
        return {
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
            "split": meta.get("split"), "data_file": meta.get("data_file"), "trained_at": meta.get("trained_at"),
            "n_train": meta.get("n_train"), "n_test": meta.get("n_test")}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/")
def dashboard_ui():
    return FileResponse(os.path.join(BASE_DIR, "static", "dashboard.html"))
