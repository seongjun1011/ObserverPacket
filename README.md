# AI 기반 실시간 네트워크 침입 탐지(IDS) 대시보드

네트워크 플로우 1건이 들어오면 **공격 유형(정상 / DDoS / PortScan / FTP-Patator / SSH-Patator)** 을 분류하고,
위험도와 탐지 근거를 실시간 관제 화면에 보여 주는 프로젝트입니다. 인공지능 모델실습 기말 과제로 만들었습니다.

![대시보드 시연 화면](docs/dashboard_demo.png)

- **공격 유형 분류**: Random Forest (지도학습)
- **이상 탐지**: Autoencoder (정상 트래픽만 학습한 비지도 모델)
- **서빙**: FastAPI 추론 서버 + 1초마다 갱신되는 웹 대시보드
- **데이터**: [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) `MachineLearningCSV` (플로우 피처 78개)

진행 기록, 수정 내역, 시행착오는 **[DEVLOG.md](DEVLOG.md)** 에 정리했습니다.

---

## 주요 결과

실제 CIC-IDS2017 데이터, 클래스당 최대 5만 행, 학습 127,320행 / 테스트 31,830행, 시드 42 기준입니다.
**시간 순서 블록 분할**(클래스별로 기록 순서상 앞 80% 학습, 뒤 20% 테스트)을 주 결과로 봅니다.

### 공격 유형 분류

| 모델 | Macro F1 (무작위 분할) | **Macro F1 (블록 분할)** | 추론 지연 중앙값 |
|---|---:|---:|---:|
| Logistic Regression | 97.15% | 97.02% | 0.41 ms |
| MLP | 99.14% | **99.19%** | 0.61 ms |
| Random Forest | **99.98%** | 98.58% | 13.15 ms |

- 무작위 분할에서는 RF가 거의 100%지만, 블록 분할에서는 RF만 1.4%p 떨어져 MLP가 1위가 됩니다. 같은 공격 세션의 비슷한 플로우가 학습·테스트에 섞이면 점수가 부풀 수 있다는 근거입니다.
- RF의 추론 지연(요청 1건, 스레드 1개)은 목표인 10ms를 넘었습니다.

### 이상 탐지 (정상 트래픽만 학습)

| 모델 | ROC-AUC (무작위 / 블록) | 공격 재현율 (무작위 / 블록) |
|---|---:|---:|
| Isolation Forest | 0.652 / 0.625 | 7.9% / 5.2% |
| Autoencoder | 0.824 / 0.757 | 29.8% / 28.7% |

비지도 이상 탐지만으로는 공격 대부분을 놓칩니다. FTP/SSH 무차별 대입 공격은 규칙적인 트래픽이라 오토인코더 복원 오차가 오히려 정상보다 작습니다.
그래서 이 시스템은 **분류기(RF)로 공격 유형을 판단하고, 오토인코더 점수는 위험도 보정에 쓰는** 구조입니다.

자세한 표(클래스별 지표, 오탐률, 공격별 재현율)와 해석은 [DEVLOG.md 4장](DEVLOG.md#4-실험-결과)에 있습니다.

---

## 시스템 구성

```
CIC-IDS2017 CSV ──> merge_cic.py ──> train.py ──> models/ (scaler, RF, Autoencoder, meta)
                                         │
                                         └──> results/ (지표 표, 그래프)

simulator.py ──POST /api/predict──> app.py (FastAPI) ──> 표준화 → RF 분류 → AE 복원 오차 → 위험도·탐지 근거
                                         │
브라우저 ──GET /api/dashboard-data (1초)──┘   static/dashboard.html
```

학습과 서버가 같은 전처리를 쓰도록 `ids_core.py` 한 곳에 데이터 정제, 표준화, 모델 정의, 위험도 계산을 모았습니다.

---

## 실행 방법

Python 3.12, GPU가 있으면 학습 시 자동 사용합니다.

```bash
pip install -r requirements.txt
```

### 1. 데이터 준비

[CIC-IDS2017 페이지](https://www.unb.ca/cic/datasets/ids-2017.html)에서 다운로드 양식을 작성한 뒤 `MachineLearningCSV.zip`(약 235MB)을 받아 `data/raw/`에 압축을 풉니다.
CSV는 `MachineLearningCVE/` 하위 폴더에 풀립니다.

```bash
python merge_cic.py --raw data/raw/MachineLearningCVE --out data/cic_ids2017_merged.csv
```

요일별 CSV를 실제 기록 시간 순서로 이어 붙이고, 대상 5개 클래스만 남깁니다 (2,573,889행).

### 2. 학습 (RTX 3080 기준 분할당 약 2분 40초)

```bash
# 무작위 분할 (대시보드가 쓰는 models/ 생성)
python train.py --data data/cic_ids2017_merged.csv --max-per-class 50000

# 시간 순서 블록 분할 (더 엄격한 평가)
python train.py --data data/cic_ids2017_merged.csv --max-per-class 50000 --split block --results-dir results_block --models-dir models_block
```

### 3. 대시보드 시연 (터미널 2개)

```bash
uvicorn app:app --port 8000
python simulator.py --rate 2 --attack-ratio 0.4
```

브라우저에서 <http://127.0.0.1:8000> 을 엽니다. 시뮬레이터는 학습에 쓰지 않은 **테스트 구간 플로우**(`models/test_samples.csv`)만 보냅니다.
저장소에 학습된 `models/`가 포함되어 있어, 데이터 없이도 3단계만으로 시연할 수 있습니다.

### Docker (미검증)

```bash
docker compose up --build
```

작업 환경에 Docker가 없어 빌드를 확인하지 못했습니다.

---

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| `POST` | `/api/predict` | 플로우 1건 → 공격 유형, 신뢰도, 위험도(0~100), 등급, 탐지 근거, 지연 시간 |
| `GET` | `/api/dashboard-data` | 공격 유형별 건수, 최근 로그 50건, 위험도 추이, 통계 |
| `GET` | `/api/model-info` | 클래스, 피처 수, 오토인코더 기준값, 분할 방식 |
| `GET` | `/healthz` | 상태 확인 |

피처 개수가 78개가 아니거나 NaN/Inf가 있으면 `422`를 반환합니다.

---

## 폴더 구성

| 경로 | 역할 |
|---|---|
| `ids_core.py` | 공통 모듈: 데이터 정제·분할, 표준화, 모델 정의, 위험도 계산, 모델 저장/불러오기 |
| `merge_cic.py` | CIC-IDS2017 요일별 CSV 병합 (실제 기록 시간 순서) |
| `train.py` | 학습 + 비교 실험 (A: LR / MLP / RF, B: Isolation Forest / Autoencoder) + 표·그래프 저장 |
| `app.py` | FastAPI 추론 서버 + 대시보드 |
| `simulator.py` | 테스트 구간 플로우를 서버로 계속 전송 |
| `static/dashboard.html` | 관제 화면 |
| `make_demo_data.py` | 합성 데모 데이터 생성 (코드 동작 확인용, 성능 수치로 사용 금지) |
| `models/`, `models_block/` | 학습된 모델 (무작위 / 블록 분할) |
| `results/`, `results_block/` | 지표 표(csv, json)와 그래프 |
| `train_*.log`, `simulator.log` | 실제 실행 로그 |
| `DEVLOG.md` | 개발 로그 |

---

## 한계

- 클래스당 5만 행으로 줄여 테스트의 정상 비율이 31%입니다 (실제 데이터는 약 88%). 실제 환경에서는 Precision이 더 낮을 수 있습니다.
- 블록 분할도 같은 공격 세션의 뒷부분을 테스트한 것으로, 처음 보는 공격에 대한 평가는 아닙니다.
- 시드 하나로 실행했습니다. 모델 간 1%p 미만 차이는 우연일 수 있습니다.
- 대시보드의 '탐지 근거'는 (RF 전역 중요도 × 표준화 편차 |z|) 간이 지표이며 SHAP 같은 개별 기여도가 아닙니다.
- 시뮬레이터의 출발지 IP는 무작위로 만든 값입니다.

---

## 데이터셋 인용

Iman Sharafaldin, Arash Habibi Lashkari, Ali A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
