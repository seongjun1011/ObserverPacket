# AI 기반 실시간 네트워크 침입 탐지·차단(IDS + 시뮬레이션 IPS) 대시보드

네트워크 플로우 1건이 들어오면 **공격 10종을 분류**하고, 학습한 적 없는 공격은 **이상 탐지로 '미지 의심'** 으로 걸러 내며,
같은 IP가 반복해서 공격하면 **차단(시뮬레이션 IPS)** 하는 과정을 실시간 관제 화면에 보여 주는 프로젝트입니다. 인공지능 모델실습 기말 과제로 만들었습니다.

![대시보드 시연 화면](docs/dashboard_v2.png)

- **오용 탐지**: Random Forest 50그루 · 깊이 10, 11클래스 (정상 + 공격 10종)
- **이상 탐지**: kNN 거리 (정상 트래픽만 기준으로 삼는 비지도 방식) → 분류기는 정상이라는데 정상과도 다른 플로우를 '미지 의심' 대기열로
- **판정**: 경보(공격 확률 ≥ 0.5) / 차단 후보(≥ 0.6, 같은 IP 10초 안 3회면 120초 차단) / 미지 의심 / 통과
- **서빙**: FastAPI 추론 서버(1건 평균 약 3ms) + 1초마다 갱신되는 웹 대시보드 + 시연용 공격 시나리오 주입
- **데이터**: [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) `MachineLearningCSV` (플로우 피처 78개, 원본 라벨 15종)

> IPS 는 **시뮬레이션**입니다. 서버 안의 차단 목록으로만 동작하며 실제 방화벽이나 네트워크 설정은 건드리지 않습니다.

진행 기록, 수정 내역, 시행착오는 **[DEVLOG.md](DEVLOG.md)** 에 정리했습니다. v1(공격 5종) → v2(공격 10종 + IPS) 확장 과정은 DEVLOG 12장입니다.

---

## 주요 결과 (v2)

실제 CIC-IDS2017 데이터로 이 저장소의 코드를 실행한 결과입니다. 원본 라벨별 **기록 순서로 학습 70% / 검증 10% / 테스트 20%** 로 나누고, 기준값은 검증 구간으로만 정한 뒤 테스트(504,156행, **정상 83%의 실제 비율**)에서 한 번 평가했습니다. IDS 지표는 공격 유형이 틀려도 "공격이라고 울렸으면" 탐지로 칩니다.

### 1. 탐지 범위 확대: 5종만 아는 모델은 새 공격 앞에서 무력

| | 기존 5종 모델 | 11클래스 모델 |
|---|---:|---:|
| 탐지율 | 54.6% | **86.8%** |
| 오탐률 (정상 중 경보) | 2.42% | **0.05%** |
| 헛경보 | 10,150건 | **216건** |

처음 보는 DoS GoldenEye · Slowhttptest · 웹 공격을 기존 모델은 0% 탐지했습니다. 오용 탐지(지도학습)는 **배운 공격만 압니다**.

### 2. 처음 보는 공격 (Leave-one-family-out: 공격 계열 하나를 학습에서 빼고 평가)

| 처음 보는 공격 | 오용 탐지 단독 | + 이상 탐지(kNN) |
|---|---:|---:|
| DoS 4종 | 4.6% | **68.0%** |
| Heartbleed (원래 학습 데이터에 없음) | 0% | **100%** |
| Infiltration (원래 학습 데이터에 없음) | 0% | **66.7%** |
| 무차별 대입 · 웹 공격 · Bot | 0 ~ 5% | 0 ~ 9% |

이상 탐지가 오용 탐지의 빈자리를 채웁니다. 다만 플로우 하나하나가 정상과 같은 모양인 **조용한 공격**(무차별 대입·웹·Bot)은 둘 다 못 잡습니다.

### 3. 오탐 제어: 경보 기준과 차단 기준을 분리

| 구성 | 탐지율 | 오탐률 | 헛경보 |
|---|---:|---:|---:|
| **RF 50/10, 차단 기준 (공격 확률 ≥ 0.6)** | 85.6% | **0.012%** | 45건 |
| RF 50/10, 경보 기준 (≥ 0.5) | 89.5% | 0.077% | 289건 |
| RF 100/20 (더 큰 모델) | 97.9% | 2.90% | 10,939건 |
| RF 50/10 + 이상 탐지 섞기 | 85.7% | 2.09% | 7,880건 |

- 더 정확한 모델(RF 100/20, LightGBM)은 시기에 따라 오탐이 수천~수만 건으로 요동쳤습니다. 차단에는 **안정적으로 낮은 오탐**이 중요해 RF 50/10을 골랐습니다.
- 이상 탐지를 경보에 섞으면 오탐이 폭발합니다 → 별도 **'미지 의심' 대기열**로 분리했습니다.
- 분석 중 **데이터셋 라벨 오류로 보이는 플로우**를 찾았습니다. 목요일 오후 정상으로 표기된 1,057건이 서로 다른 포트 960개를 찌르는 전형적인 포트 스캔이었습니다 (DEVLOG 12-6).

### 4. 최종 파이프라인과 서버

- 테스트 50만 건: 공격 탐지율 **89.5%**, 정상이 차단 후보가 된 비율 **0.013%**, 미학습 Heartbleed 11건 중 8건을 미지 의심으로 분류
- 1건 추론 지연: RF 트리를 직접 순회(`ids_core.FastForest`, sklearn 과 결과 동일)해 **7.6ms → 0.2ms**, 서버 전체 평균 **약 3ms**
- 시연: SSH 무차별 대입 40건 주입 → 경보, 경보, **차단**, 이후 37건은 모델에 넣기 전에 버림

<details>
<summary>v1 결과 (공격 5종, 시드 3개 평균)</summary>

| 모델 | Macro F1 (무작위 분할) | Macro F1 (블록 분할) | 추론 지연 중앙값 |
|---|---:|---:|---:|
| Logistic Regression | 96.86 ± 0.48% | 97.08 ± 0.17% | 0.41 ms |
| MLP | 98.37 ± 0.70% | 98.59 ± 1.03% | 0.50 ms |
| RF 100그루 · 깊이 20 | 99.94 ± 0.04% | 98.92 ± 0.29% | 13.00 ms |
| RF 50그루 · 깊이 10 | - | 99.12 ± 0.14% | 7.40 ms |

- 무작위 분할은 같은 공격 세션의 비슷한 플로우를 외워 점수가 부풉니다.
- 트리 수를 줄여도 F1은 거의 그대로, 지연은 트리 수에 비례합니다.
- 실제 비율(정상 90%)에서는 정확도 97.9%에도 헛경보가 약 9,400건이었습니다 (기저율 함정).

![지연 vs 성능](results_block/figures/fig_tradeoff.png)

자세한 내용은 [DEVLOG.md 4장](DEVLOG.md#4-실험-결과).
</details>

---

## 시스템 구성

```
CIC-IDS2017 CSV ─> merge_cic.py --keep-all ─> v2lib.py (시간 순서 70/10/20 분할 캐시)
                                                 ├─> exp1~5_*.py ─> results_v2/ (실험 표)
                                                 └─> train_v2.py ─> models_v2/ (RF, kNN 기준 표본, 기준값, 테스트 샘플)

simulator.py ────────── POST /api/predict ──────┐
대시보드 공격 주입 버튼 ─ POST /api/demo/inject ──┤
                                                ▼
     app.py: [차단된 IP? → 버림] → RF 공격 확률 + kNN 이상 점수 → 경보/차단 후보/미지 의심/통과
             → IPS 규칙(같은 IP 반복 → 차단 목록) · 미지 의심 대기열(분석가 판정 → feedback/ 재학습 데이터)
                                                │
브라우저 ── GET /api/dashboard-data (1초) ───────┘   static/dashboard.html
```

---

## 실행 방법

Python 3.12. GPU가 있으면 실험에서 자동 사용합니다.

```bash
pip install -r requirements.txt
```

### 바로 시연하기 (데이터 없이)

저장소에 학습된 `models_v2/`가 포함되어 있습니다. 터미널 2개에서:

```bash
uvicorn app:app --port 8000
python simulator.py --rate 2 --attack-ratio 0.4
```

브라우저에서 <http://127.0.0.1:8000> 을 엽니다.

- 시뮬레이터는 학습에 쓰지 않은 **테스트 구간 플로우**(`models_v2/test_samples.csv`)만 보냅니다.
- **공격 시나리오 주입 › 학습한 공격**: 공격자 1명이 몰아치는 장면을 재생 → IPS가 몇 건 만에 차단하고 이후 플로우를 버리는 과정을 볼 수 있습니다.
- **학습에 없던 공격**(Heartbleed, 내부 침투): 분류기는 모르는 공격이라 '미지 의심' 대기열로 갑니다. 공격/정상 버튼으로 판정하면 `feedback/review_labels.jsonl` 에 재학습용으로 저장됩니다.
- IPS 스위치를 끄면 탐지만 하는 IDS로 동작합니다.

### 처음부터 재현하기

1. [CIC-IDS2017 페이지](https://www.unb.ca/cic/datasets/ids-2017.html)에서 다운로드 양식을 작성한 뒤 `MachineLearningCSV.zip`(약 235MB)을 받아 `data/raw/`에 압축을 풉니다.
2. 병합 (8개 요일별 CSV를 실제 기록 시간 순서로, 라벨 15종 전체 유지, 2,830,743행):
   ```bash
   python merge_cic.py --raw data/raw/MachineLearningCVE --out data/cic_ids2017_all.csv --keep-all
   ```
3. 실험과 서버용 모델:
   ```bash
   python exp1_coverage.py     # 탐지 범위 (처음 실행 시 cache/ 에 분할 캐시 생성, 약 90초)
   python exp2_models.py       # RF vs LightGBM, 클래스 가중치
   python exp3_anomaly.py      # 이상 탐지 4종 x 전처리 2종
   python exp4_zeroday.py      # 처음 보는 공격
   python exp5_hybrid.py       # 경보·차단 기준 탐색
   python train_v2.py          # models_v2/ 생성 + 최종 파이프라인 평가
   ```
4. v1(공격 5종) 실험 재현은 [DEVLOG.md 9장](DEVLOG.md#9-재현-방법).

### Docker (미검증)

```bash
docker compose up --build
```

`models_v2/`를 컨테이너에 연결합니다. 작업 환경에 Docker가 없어 빌드를 확인하지 못했습니다.

---

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| `POST` | `/api/predict` | 플로우 1건 → 공격 유형, 조치(ALLOW/ALERT/BLOCK/REVIEW/DROP), 신뢰도, 위험도, 탐지 근거, 지연 |
| `POST` | `/api/demo/inject` | 시연용 `{attack, count, rate}`: 테스트 샘플의 공격 플로우를 새 공격자 주소(203.0.113.x)로 재생 |
| `GET` | `/api/ips` | IPS 설정, 차단 목록, 누적 차단·버린 플로우 |
| `POST` | `/api/ips/config` | `{enabled, window_s, hits, ttl_s}` IPS 켜기/끄기·규칙 변경 |
| `POST` | `/api/ips/unblock` | `{ip}` 차단 해제 |
| `POST` | `/api/review/{id}` | `{verdict, label?}` (verdict = `attack` 또는 `benign`) 미지 의심 건 판정 → 재학습 데이터로 저장 |
| `GET` | `/api/dashboard-data` | 대시보드 집계 (유형·조치별 건수, 로그 50건, 위험도 추이, IPS, 대기열, 통계) |
| `GET` | `/api/model-info` | 클래스, 분류기, 이상 탐지, 기준값, 주입 가능한 공격 |
| `GET` | `/healthz` | 상태 확인 |

잘못된 입력은 `422`, 주입 중 재요청은 `409`, 없는 대상은 `404`를 반환합니다.

---

## 폴더 구성

| 경로 | 역할 |
|---|---|
| `app.py` | FastAPI 추론 서버: 3단 판정, 시뮬레이션 IPS, 미지 의심 대기열, 공격 주입 |
| `ids_core.py` | 공통 모듈 (v1 전처리·모델, 탐지 근거, `FastForest` 1건 고속 추론) |
| `v2lib.py` | v2 공통: 라벨 체계, 시간 순서 70/10/20 분할 캐시, 로그 전처리, IDS 지표 |
| `exp1_coverage.py` ~ `exp5_hybrid.py` | v2 실험 1~5 |
| `train_v2.py` | 서버용 v2 모델 학습 + 최종 파이프라인 평가 |
| `merge_cic.py` | CIC-IDS2017 요일별 CSV 병합 (실제 기록 시간 순서, 라벨 정규화) |
| `simulator.py` | 테스트 구간 플로우를 서버로 계속 전송 |
| `static/dashboard.html` | 관제 화면 |
| `models_v2/` | **서버가 쓰는 모델** |
| `results_v2/` | v2 실험 결과 (json, csv) |
| `train.py`, `tradeoff.py`, `seed_summary.py` | v1 실험 (공격 5종) |
| `models/`, `models_block/`, `results*/`, `runs/` | v1 모델과 결과 |
| `make_demo_data.py` | 합성 데모 데이터 생성 (코드 동작 확인용, 성능 수치로 사용 금지) |
| `DEVLOG.md` | 개발 로그 |

---

## 한계

- **실시간 캡처가 아니라 재생이고, IPS는 시뮬레이션입니다.** 실제 감시는 패킷 캡처 → CICFlowMeter(같은 78개 피처) → `/api/predict`, 실제 차단은 차단 판정을 방화벽 API로 넘기는 연결이 필요합니다.
- **조용한 공격(무차별 대입·웹·Bot)은 처음 보면 못 잡습니다.** 플로우 단위가 아니라 IP별 시간창 집계 피처가 필요합니다. Bot은 학습한 상태에서도 0% (행동이 시간에 따라 변함).
- **기준선이 시기에 따라 옮겨 갑니다.** 검증 시기에 맞춘 오탐률 1%가 다른 시기에는 5~7%가 되기도 했습니다.
- **라벨 오류 판단은 추정입니다.** IP가 없는 CSV라 일부는 확정하지 못했습니다.
- v2 수치는 시드 42 한 번의 결과입니다 (v1은 시드 3개 반복).
- '탐지 근거'는 (RF 전역 중요도 × 표준화 편차 |z|) 간이 지표이며 SHAP 같은 개별 기여도가 아닙니다.

---

## 데이터셋 인용

Iman Sharafaldin, Arash Habibi Lashkari, Ali A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
