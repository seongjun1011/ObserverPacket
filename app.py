"""
FastAPI 실시간 추론 서버 + 관제 대시보드 (v2: 공격 10종 + 미지 공격 의심 + 시뮬레이션 IPS)

판정 4단계 (train_v2.py 에서 검증 구간으로 정한 기준)
  BLOCK 후보  : 분류기 공격 확률 >= 0.6  -> IPS 엔진이 '같은 IP 반복'까지 확인되면 차단 목록에 등록
  ALERT       : 분류기 공격 확률 >= 0.5  (IDS 경보)
  REVIEW      : 분류기는 정상인데 kNN 이상 점수가 기준선 초과 -> 차단하지 않고 '분석가 확인 대기열'로
  ALLOW       : 그 외
  DROP        : 이미 차단된 IP 에서 온 플로우 (IPS 가 모델에 넣기 전에 버림)

  POST /api/predict           플로우 1건 판정
  GET  /api/dashboard-data    대시보드 집계 (1초마다)
  GET  /api/model-info        모델 정보
  POST /api/demo/inject       시연용 공격 시나리오 주입 (미학습 공격 Heartbleed·Infiltration 포함)
  GET  /api/ips               IPS 설정·차단 목록       POST /api/ips/config   IPS 켜기/끄기·규칙 변경
  POST /api/ips/unblock       차단 해제
  POST /api/review/{id}       미지 의심 건 분석가 판정 (공격/정상) -> feedback/review_labels.jsonl (재학습용)

※ IPS 는 시뮬레이션: 서버 안의 차단 목록으로만 동작하며 실제 방화벽·네트워크 설정은 건드리지 않음
실행: uvicorn app:app --host 0.0.0.0 --port 8000
"""
import json
import os
import threading
import time
from collections import deque
from typing import Dict, List, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import ids_serving as core

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models_v2"))
FEEDBACK_PATH = os.environ.get("FEEDBACK_PATH", os.path.join(BASE_DIR, "feedback", "review_labels.jsonl"))

app = FastAPI(title="AI Network IDS/IPS Dashboard")

# ------------------------------------------------------------------ 모델 불러오기
_need = ["rf.joblib", "knn_scaler.joblib", "knn_ref.npy", "meta.json"]
_missing = [n for n in _need if not os.path.exists(os.path.join(MODELS_DIR, n))]
if _missing:
    raise FileNotFoundError(f"'{MODELS_DIR}' 에 {_missing} 가 없습니다. python train_v2.py 를 먼저 실행하세요.")
with open(os.path.join(MODELS_DIR, "meta.json"), encoding="utf-8") as f:
    meta = json.load(f)
rf = joblib.load(os.path.join(MODELS_DIR, "rf.joblib"))
rf.n_jobs = 1                                          # 1건 추론은 병렬화 오버헤드가 더 큼
# 1건 추론은 트리를 직접 순회 (sklearn 호출 대비 약 37배 빠름: 7.6ms -> 0.2ms). 시작할 때 sklearn 결과와 같은지 확인
fast_rf = core.FastForest(rf)
_chk = np.random.RandomState(0).normal(0, 1e4, size=(20, rf.n_features_in_)).clip(0)
assert np.allclose(rf.predict_proba(_chk.astype(np.float32)), [fast_rf.predict_proba_one(r) for r in _chk]), "FastForest 불일치"
knn_scaler = joblib.load(os.path.join(MODELS_DIR, "knn_scaler.joblib"))
knn_ref = np.load(os.path.join(MODELS_DIR, "knn_ref.npy")).astype(np.float64)
knn_ref_sq = (knn_ref ** 2).sum(1)
TH = meta["thresholds"]
classes: List[str] = list(rf.classes_)
BENIGN_COL = classes.index(core.BENIGN)
feature_names: List[str] = meta["feature_names"]
importances = np.asarray(meta["rf_importances"])
UNSEEN = meta.get("unseen_labels", [])
# 피드백 기억(retrain_v2.py 로 만든 모델에만 있음): 분석가가 '공격'으로 확인한 표본. 반경 안의 플로우는 그 이름으로 차단 후보
_mem_path = os.path.join(MODELS_DIR, "feedback_memory.npz")
if os.path.exists(_mem_path):
    _m = np.load(_mem_path)
    mem_M, mem_labels, mem_radius = _m["M"].astype(np.float64), [str(x) for x in _m["labels"]], _m["radius"]
else:
    mem_M, mem_labels, mem_radius = np.zeros((0, len(meta["feature_names"]))), [], np.zeros(0)

# ------------------------------------------------------------------ 공유 상태 (잠금으로 보호)
lock = threading.Lock()
recent_logs = deque(maxlen=50)
risk_history = deque(maxlen=60)
attack_counts: Dict[str, int] = {c: 0 for c in classes}
action_counts: Dict[str, int] = {a: 0 for a in ["ALLOW", "ALERT", "BLOCK", "REVIEW", "DROP"]}
severity_counts: Dict[str, int] = {"SAFE": 0, "WARNING": 0, "CRITICAL": 0}
stats = {"total": 0, "inferred": 0, "latency_sum": 0.0, "labeled": 0, "correct": 0}
STARTED_AT = time.time()

# IPS: 같은 IP 에서 window_s 초 안에 '차단 후보'가 hits 번 이상 -> ttl_s 초 동안 차단
# (플로우 1건만 보고 막으면 오탐 1건이 곧 정상 사용자 차단이 되므로 반복을 요구. 무차별 대입처럼 반복하는 공격은 오히려 잘 걸림)
ips = {"enabled": True, "window_s": 10, "hits": 3, "ttl_s": 120}
WHITELIST = {"10.0.0.1", "10.0.0.53"}                   # 게이트웨이·DNS 처럼 막으면 망 전체가 멈추는 주소는 절대 차단하지 않음
hit_times: Dict[str, deque] = {}
blocked: Dict[str, dict] = {}
ips_stats = {"blocks": 0, "dropped": 0}

# 미지 공격 의심 대기열 (분석가가 공격/정상으로 판정 -> 재학습 데이터로 저장)
review_queue: deque = deque(maxlen=100)
review_stats = {"queued": 0, "attack": 0, "benign": 0}
_review_seq = 0


def knn_score(z):
    d2 = np.maximum(knn_ref_sq - 2 * knn_ref @ z + z @ z, 0)
    k = TH["knn_k"]
    return float(np.sqrt(np.partition(d2, k)[:k]).mean())


def risk_of(action, p_atk, anom_ratio):
    """위험도 0~100: 차단 후보·경보는 분류기 확률, 미지 의심은 이상 점수 배율(기준선의 몇 배)로 40~74(주의) 구간에 배치"""
    if action in ("BLOCK", "ALERT"):
        return round(p_atk * 100, 1)
    if action == "REVIEW":
        return round(float(np.clip(40 + 17 * np.log2(anom_ratio), 40, 74)), 1)
    return round(min(35.0, max(p_atk * 100, anom_ratio * 35)), 1)


def severity_of(risk):
    return "SAFE" if risk < 40 else ("WARNING" if risk < 75 else "CRITICAL")


def _expire_blocks(now):
    for ip in [ip for ip, dq in hit_times.items() if not dq or now - dq[-1] > ips["window_s"]]:
        del hit_times[ip]                                         # 오래된 누적 기록 삭제 (IP 가 계속 바뀌어도 메모리가 늘지 않게)
    for ip in [ip for ip, b in blocked.items() if b["until"] <= now]:
        del blocked[ip]


class PacketFlowRequest(BaseModel):
    src_ip: str = Field(max_length=64)
    dst_ip: str = Field(max_length=64)
    dst_port: int
    features: List[float]
    true_label: Optional[str] = Field(default=None, max_length=64)   # 시연용 정답: 추론에는 쓰지 않고 집계에만 사용


@app.post("/api/predict")
def predict_traffic(req: PacketFlowRequest):
    if len(req.features) != len(feature_names):
        raise HTTPException(422, f"features 길이는 {len(feature_names)} 이어야 합니다 (받은 길이 {len(req.features)})")
    arr = np.asarray(req.features, dtype=np.float64).reshape(1, -1)
    if not np.isfinite(arr).all():
        raise HTTPException(422, "features 에 NaN/Inf 가 있습니다")
    return infer(arr, req.src_ip, req.dst_ip, req.dst_port, req.true_label)


def infer(arr, src_ip, dst_ip, dst_port, true_label=None, source="simulator"):
    """플로우 1건: IPS 차단 확인 -> 분류 + 이상 점수 -> 4단계 판정 -> IPS 규칙 -> 집계"""
    global _review_seq
    t0 = time.perf_counter()
    now = time.time()
    with lock:
        _expire_blocks(now)
        drop = ips["enabled"] and src_ip in blocked
        if drop:
            blocked[src_ip]["dropped"] += 1
            drop_attack = blocked[src_ip]["attack"]               # 잠금 안에서 읽어 둠 (직후 해제돼도 이름이 사라지지 않게)
    if drop:                                                      # 실제 IPS 처럼 모델에 넣기 전에 버림
        rec = {"timestamp": time.strftime("%H:%M:%S"), "src_ip": src_ip, "dst_ip": dst_ip, "dst_port": dst_port,
               "attack_type": drop_attack, "confidence": None, "risk_score": 100.0,
               "severity": "CRITICAL", "action": "DROP", "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
               "top_features": [], "true_label": true_label, "source": source, "correct": None, "anomaly_ratio": None}
        with lock:
            ips_stats["dropped"] += 1
            action_counts["DROP"] += 1
            stats["total"] += 1
            recent_logs.appendleft(rec)
            risk_history.append(100.0)
            severity_counts["CRITICAL"] += 1
        return rec

    probs = fast_rf.predict_proba_one(arr[0])                     # 1) 오용 탐지: 11클래스 확률 (트리는 스케일링 불필요)
    p_atk = float(1 - probs[BENIGN_COL])
    k = int(np.argmax(probs))
    attack_type = classes[k]
    z = np.clip(knn_scaler.transform(arr), -10, 10)[0]            # 2) 이상 탐지: 정상 기준 표본까지의 kNN 거리
    anom = knn_score(z)
    ratio = anom / TH["knn"]

    if p_atk >= TH["block"]:                                     # 3) 판정
        action = "BLOCK"
    elif p_atk >= TH["alert"]:
        action = "ALERT"
    elif ratio > 1:
        action = "REVIEW"
    else:
        action = "ALLOW"
    if action in ("ALLOW", "REVIEW") and len(mem_M):              # 피드백 기억: 분석가가 확인한 공격과 거의 같으면 차단 후보
        dist = np.sqrt(((mem_M - z) ** 2).sum(1))
        j = int(dist.argmin())
        if dist[j] < mem_radius[j]:
            action, attack_type = "BLOCK", mem_labels[j]
            p_atk = max(p_atk, 0.95)                              # 위험도 표시용 (분석가 확인 = 높은 확신)
    if action in ("BLOCK", "ALERT") and attack_type == core.BENIGN:   # 공격 확률 합은 높지만 최다 클래스가 정상인 경우
        attack_type = classes[int(np.argmax(np.where(np.arange(len(classes)) == BENIGN_COL, -1, probs)))]
    shown_type = "UNKNOWN" if action == "REVIEW" else (attack_type if action != "ALLOW" else core.BENIGN)
    conf_p = float(probs[classes.index(attack_type)]) if attack_type in classes else p_atk
    risk = risk_of(action, p_atk, ratio)
    severity = severity_of(risk)
    zs = (arr[0] - knn_scaler.mean_) / knn_scaler.scale_
    why = core.top_features(np.clip(zs, -10, 10), importances, feature_names) if action != "ALLOW" else []

    # 4) IPS 규칙: 차단 후보가 같은 IP 에서 반복되면 차단
    newly_blocked = False
    if action == "BLOCK":
        with lock:
            if ips["enabled"] and src_ip not in WHITELIST:
                dq = hit_times.setdefault(src_ip, deque())
                dq.append(now)
                while dq and now - dq[0] > ips["window_s"]:
                    dq.popleft()
                if len(dq) >= ips["hits"]:
                    blocked[src_ip] = {"ip": src_ip, "since": now, "until": now + ips["ttl_s"], "attack": shown_type,
                                       "hits": len(dq), "dropped": 0, "reason": f"{ips['window_s']}초 안에 차단 후보 {len(dq)}회"}
                    ips_stats["blocks"] += 1
                    newly_blocked = True
                    dq.clear()
        if not newly_blocked:
            action = "ALERT"                                      # 아직 반복 조건 미충족: 경보만 (차단 후보로 누적 중)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    if true_label is None:
        correct = None
    elif true_label in classes:
        correct = true_label == shown_type
    else:                                                         # 미학습 공격: 어떤 식으로든 걸러냈으면(ALLOW 가 아니면) 탐지 성공
        correct = action != "ALLOW"
    rec = {"timestamp": time.strftime("%H:%M:%S"), "src_ip": src_ip, "dst_ip": dst_ip, "dst_port": dst_port,
           "attack_type": shown_type, "confidence": round(conf_p * 100, 1),
           "p_attack": round(p_atk * 100, 1), "anomaly_ratio": round(ratio, 2), "risk_score": risk, "severity": severity,
           "action": "BLOCK" if newly_blocked else action, "latency_ms": latency_ms, "top_features": why,
           "true_label": true_label, "source": source, "correct": correct}
    with lock:
        attack_counts[shown_type] = attack_counts.get(shown_type, 0) + 1
        action_counts[rec["action"]] += 1
        recent_logs.appendleft(rec)
        risk_history.append(risk)
        severity_counts[severity] += 1
        stats["total"] += 1
        stats["inferred"] += 1
        stats["latency_sum"] += latency_ms
        if correct is not None:
            stats["labeled"] += 1
            stats["correct"] += int(correct)
        if action == "REVIEW":
            _review_seq += 1
            review_stats["queued"] += 1
            review_queue.appendleft({"id": _review_seq, "timestamp": rec["timestamp"], "src_ip": src_ip, "dst_ip": dst_ip,
                                     "dst_port": dst_port, "anomaly_ratio": rec["anomaly_ratio"], "top_features": why,
                                     "true_label": true_label, "features": arr[0].tolist()})
    return rec


# ------------------------------------------------------------------ 시연용 공격 주입
ATTACKER_NET = "203.0.113."                  # 문서·예시용 예약 대역(TEST-NET-3), 실제 호스트 아님
VICTIM_IP = "10.0.0.5"


def _new_attacker_ip():
    """주입마다 새 공격자 주소: 앞 시연에서 차단된 IP 를 다시 쓰면 플로우가 전부 '버림' 처리돼 다음 시연이 보이지 않음"""
    import random
    with lock:
        used = set(blocked)
    for _ in range(100):
        ip = f"{ATTACKER_NET}{random.randint(10, 250)}"
        if ip not in used:
            return ip
    return f"{ATTACKER_NET}66"


_samples = None
injection = {"attack": None, "total": 0, "done": 0}


def _load_samples():
    global _samples
    if _samples is None:
        import pandas as pd
        path = os.path.join(MODELS_DIR, "test_samples.csv")
        if not os.path.exists(path):
            raise HTTPException(503, f"{path} 가 없습니다. train_v2.py 를 먼저 실행하세요.")
        _samples = pd.read_csv(path)
    return _samples


class InjectRequest(BaseModel):
    attack: str = Field(max_length=64)
    count: int = Field(default=40, ge=1, le=300)
    rate: float = Field(default=8.0, gt=0, le=50)


def _run_injection(rows, attack, rate, attacker_ip):
    feat_cols = [c for c in rows.columns if c != "Label"]
    for _, row in rows.iterrows():
        arr = row[feat_cols].to_numpy(dtype=np.float64).reshape(1, -1)
        port = int(row["Destination Port"]) if "Destination Port" in row else 0
        infer(arr, attacker_ip, VICTIM_IP, port, true_label=attack, source="inject")
        with lock:
            injection["done"] += 1
        time.sleep(1.0 / rate)
    with lock:
        injection["attack"] = None


def injectable():
    return [c for c in classes if c != core.BENIGN] + UNSEEN


@app.post("/api/demo/inject")
def demo_inject(req: InjectRequest):
    if req.attack not in injectable():
        raise HTTPException(422, f"attack 은 {injectable()} 중 하나여야 합니다")
    df = _load_samples()
    pool = df[df["Label"] == req.attack]
    if pool.empty:
        raise HTTPException(503, f"테스트 샘플에 {req.attack} 가 없습니다")
    with lock:
        if injection["attack"] is not None:
            raise HTTPException(409, f"이미 {injection['attack']} 주입이 진행 중입니다")
        injection.update(attack=req.attack, total=req.count, done=0)
    attacker_ip = _new_attacker_ip()
    with lock:
        injection["attacker_ip"] = attacker_ip
    rows = pool.sample(n=req.count, replace=len(pool) < req.count)
    threading.Thread(target=_run_injection, args=(rows, req.attack, req.rate, attacker_ip), daemon=True).start()
    return {"started": req.attack, "count": req.count, "attacker_ip": attacker_ip}


# ------------------------------------------------------------------ IPS 관리
class IpsConfig(BaseModel):
    enabled: Optional[bool] = None
    window_s: Optional[int] = Field(default=None, ge=1, le=600)
    hits: Optional[int] = Field(default=None, ge=1, le=100)
    ttl_s: Optional[int] = Field(default=None, ge=10, le=86400)


class UnblockRequest(BaseModel):
    ip: str = Field(max_length=64)


def _ips_view(now):
    _expire_blocks(now)
    return {**ips, "whitelist": sorted(WHITELIST), **ips_stats,
            "blocked": [{**b, "remaining_s": int(b["until"] - now), "since": time.strftime("%H:%M:%S", time.localtime(b["since"]))}
                        for b in sorted(blocked.values(), key=lambda b: -b["since"])]}


@app.get("/api/ips")
def ips_status():
    with lock:
        return _ips_view(time.time())


@app.post("/api/ips/config")
def ips_config(cfg: IpsConfig):
    with lock:
        for k, v in cfg.model_dump(exclude_none=True).items():
            ips[k] = v
        if not ips["enabled"]:
            hit_times.clear()
        return _ips_view(time.time())


@app.post("/api/ips/unblock")
def ips_unblock(req: UnblockRequest):
    with lock:
        if blocked.pop(req.ip, None) is None:
            raise HTTPException(404, f"{req.ip} 는 차단 목록에 없습니다")
        hit_times.pop(req.ip, None)
        return _ips_view(time.time())


# ------------------------------------------------------------------ 미지 의심 대기열
class ReviewVerdict(BaseModel):
    verdict: str = Field(pattern="^(attack|benign)$")
    label: Optional[str] = Field(default=None, max_length=64)    # 분석가가 붙인 공격 이름 (선택)


@app.post("/api/review/{item_id}")
def review(item_id: int, v: ReviewVerdict):
    with lock:
        item = next((x for x in review_queue if x["id"] == item_id), None)
        if item is None:
            raise HTTPException(404, "대기열에 없는 항목입니다")
        review_queue.remove(item)
        review_stats[v.verdict] += 1
    os.makedirs(os.path.dirname(FEEDBACK_PATH), exist_ok=True)
    with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:        # 재학습 때 쓸 '분석가 라벨' 데이터
        f.write(json.dumps({"reviewed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "verdict": v.verdict,
                            "label": v.label or ("UNKNOWN_ATTACK" if v.verdict == "attack" else core.BENIGN),
                            "true_label_demo": item["true_label"], "features": item["features"]}, ensure_ascii=False) + "\n")
    return {"ok": True, **review_stats}


# ------------------------------------------------------------------ 대시보드 데이터
@app.get("/api/dashboard-data")
def dashboard_data():
    now = time.time()
    with lock:
        inf = stats["inferred"]
        return {
            "injection": dict(injection),
            "counts": dict(attack_counts),
            "actions": dict(action_counts),
            "severity_counts": dict(severity_counts),
            "uptime_s": int(now - STARTED_AT),
            "logs": list(recent_logs),
            "risk_history": list(risk_history),
            "ips": _ips_view(now),
            "review": {**review_stats, "pending": len(review_queue),
                       "items": [{k: v for k, v in x.items() if k != "features"} for x in list(review_queue)[:8]]},
            "stats": {
                "total": stats["total"],
                "avg_latency_ms": round(stats["latency_sum"] / inf, 2) if inf else None,
                "labeled": stats["labeled"],
                "accuracy_pct": round(stats["correct"] / stats["labeled"] * 100, 1) if stats["labeled"] else None,
            },
        }


@app.get("/api/model-info")
def model_info():
    return {"classes": classes, "n_features": len(feature_names), "classifier": meta["classifier"],
            "anomaly": meta["anomaly"], "thresholds": TH, "models_dir": os.path.basename(MODELS_DIR),
            "split": meta.get("split"), "data_file": meta.get("data_file"), "trained_at": meta.get("trained_at"),
            "n_train": meta.get("n_train"), "n_test": meta.get("n_test"), "injectable": injectable(),
            "unseen": UNSEEN, "feedback_memory": meta.get("feedback_memory")}


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/")
def dashboard_ui():
    return FileResponse(os.path.join(BASE_DIR, "static", "dashboard.html"))
