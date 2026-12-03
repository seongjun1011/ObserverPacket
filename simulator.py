"""
실시간 네트워크 트래픽 시뮬레이터

train_v2.py 가 따로 떼어 둔 '테스트 구간' 플로우(models_v2/test_samples.csv, 기본값)를 골라 /api/predict 로 계속 전송합니다.
(학습에 쓴 데이터로 시연하면 결과가 좋아 보이는 착시가 생기므로, 학습에 쓰지 않은 데이터만 사용)
정답 라벨도 함께 보내 대시보드가 '시연 중 정확도'를 집계합니다.

실행: python simulator.py --rate 2 --attack-ratio 0.4
      python simulator.py --count 200 --rate 20        (200건만 빠르게 전송하고 종료)
"""
import argparse
import os
import random
import sys
import time

import pandas as pd
import requests

parser = argparse.ArgumentParser()
parser.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8000/api/predict"))
parser.add_argument("--samples", default=os.environ.get("SAMPLES", "models_v2/test_samples.csv"))
parser.add_argument("--rate", type=float, default=2.0, help="초당 전송 건수")
parser.add_argument("--attack-ratio", type=float, default=0.4, help="공격 플로우 비율 (0~1)")
parser.add_argument("--count", type=int, default=0, help="전송 건수 (0=무한)")
parser.add_argument("--seed", type=int, default=None)
args = parser.parse_args()

if args.seed is not None:
    random.seed(args.seed)

df = pd.read_csv(args.samples)
feature_cols = [c for c in df.columns if c != "Label"]
benign = df[df["Label"] == "BENIGN"]
attack = df[df["Label"] != "BENIGN"]
if benign.empty or attack.empty:
    sys.exit("샘플 파일에 정상/공격 플로우가 모두 있어야 합니다.")

base = args.url.rsplit("/api/", 1)[0]
for i in range(60):                                         # 서버가 뜰 때까지 대기 (Docker Compose 에서 순서가 어긋날 수 있음)
    try:
        info = requests.get(base + "/api/model-info", timeout=2).json()
        break
    except Exception:
        if i == 0:
            print(f"서버 연결 대기 중: {base}")
        time.sleep(1)
else:
    sys.exit("서버에 연결하지 못했습니다. uvicorn app:app 이 실행 중인지 확인하세요.")
if info["n_features"] != len(feature_cols):
    sys.exit(f"피처 수 불일치: 서버 {info['n_features']} vs 샘플 {len(feature_cols)}")

print(f"시뮬레이터 시작: 초당 {args.rate}건, 공격 비율 {args.attack_ratio:.0%}, 학습 분할 방식 {info.get('split')}")
sent = judged = correct = 0
while args.count == 0 or sent < args.count:
    pool = attack if random.random() < args.attack_ratio else benign
    row = pool.sample(n=1).iloc[0]
    payload = {
        "src_ip": f"192.168.1.{random.randint(10, 240)}", "dst_ip": "10.0.0.5",
        "dst_port": int(row["Destination Port"]) if "Destination Port" in row else 80,
        "features": [float(row[c]) for c in feature_cols], "true_label": row["Label"],
    }
    try:
        res = requests.post(args.url, json=payload, timeout=5)
        res.raise_for_status()
        r = res.json()
        sent += 1
        judged += int(r["correct"] is not None)            # 이미 차단된 IP 라 버려진(DROP) 건은 판정을 안 했으므로 정확도에서 제외
        correct += int(bool(r["correct"]))
        mark = {True: "O", False: "X", None: "-"}[r["correct"]]
        print(f"[{sent:>5}] 정답 {row['Label']:<12s} 예측 {r['attack_type']:<12s} {mark}  "
              f"{r.get('action', ''):<6s} 위험도 {r['risk_score']:>5.1f} {r['severity']:<8s} 지연 {r['latency_ms']:.2f}ms  (누적 정확도 {correct / max(judged, 1):.1%})")
    except Exception as e:
        print("전송 실패:", e)
    time.sleep(1.0 / args.rate)
print(f"종료: {sent}건 전송, 판정 {judged}건, 누적 정확도 {correct / max(judged, 1):.1%}")
