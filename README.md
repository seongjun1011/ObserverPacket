# AI 기반 실시간 네트워크 침입 탐지(IDS) 대시보드

네트워크 플로우 1건이 들어오면 **공격 유형(정상 / DDoS / PortScan / FTP-Patator / SSH-Patator)** 을 분류하고,
위험도와 탐지 근거를 실시간 관제 화면에 보여 주는 프로젝트입니다. 인공지능 모델실습 기말 과제로 만들었습니다.

![대시보드 시연 화면](docs/dashboard_demo.png)

- **공격 유형 분류**: Random Forest 50그루 · 깊이 10 (지도학습, 시간 순서 블록 분할로 학습)
- **이상 탐지**: Autoencoder (정상 트래픽만 학습한 비지도 모델, 위험도 보정에 사용)
- **서빙**: FastAPI 추론 서버 + 1초마다 갱신되는 웹 대시보드 + 시연용 공격 시나리오 주입
- **데이터**: [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) `MachineLearningCSV` (플로우 피처 78개)

진행 기록, 수정 내역, 시행착오는 **[DEVLOG.md](DEVLOG.md)** 에 정리했습니다.

---

## 주요 결과

실제 CIC-IDS2017 데이터로 이 저장소의 코드를 실행한 결과입니다.
**시간 순서 블록 분할**(클래스별로 기록 순서상 앞 80% 학습, 뒤 20% 테스트)을 주 결과로 보고, **시드 3개(42 · 7 · 123) 평균 ± 표준편차**로 적었습니다.

### 1. 공격 유형 분류 (클래스당 최대 5만 행)

| 모델 | Macro F1 (무작위 분할) | **Macro F1 (블록 분할)** | 추론 지연 중앙값 |
|---|---:|---:|---:|
| Logistic Regression | 96.86 ± 0.48% | 97.08 ± 0.17% | 0.41 ms |
| MLP | 98.37 ± 0.70% | 98.59 ± 1.03% | 0.50 ms |
| RF 100그루 · 깊이 20 | **99.94 ± 0.04%** | 98.92 ± 0.29% | 13.00 ms |
| **RF 50그루 · 깊이 10 (서버용)** | - | **99.12 ± 0.14%** | **7.40 ms** |

- **무작위 분할은 점수가 부풉니다.** 같은 공격 세션의 비슷한 플로우가 학습·테스트에 섞이면 RF가 외워서 맞힙니다. 블록 분할에서는 약 1.0%p 떨어집니다.
- **트리 수를 줄여도 F1은 거의 그대로, 지연은 트리 수에 비례**해 줄어듭니다. 깊이 10이 깊이 20보다 오히려 낫습니다(과적합 감소). → 서버용으로 50그루 · 깊이 10 선택, 지연 목표 10ms 달성.
- MLP는 가장 빠르지만 시드에 따라 97.4~99.2%로 흔들려 서버 기본값에서 뺐습니다 (`CLASSIFIER=mlp`로 선택 가능).

![지연 vs 성능](results_block/figures/fig_tradeoff.png)

### 2. 실제 클래스 비율에서는 헛경보가 문제 (전체 232만 행, 정상 90%)

| 모델 | 정확도 | Macro F1 | Macro Precision | 정상을 공격으로 오판 |
|---|---:|---:|---:|---:|
| MLP | 99.69% | 92.15% | 87.33% | 약 1,300건 |
| Random Forest | 97.93% | **95.76%** | **94.61%** | 약 9,400건 |

정상이 압도적으로 많으면 정상을 2%만 틀려도 그 건수가 진짜 공격 수와 맞먹습니다 (기저율 함정). RF의 DDoS 경보는 4건 중 1건이 헛경보입니다(Precision 73%).
**정확도가 아니라 Precision(경보 중 진짜 공격의 비율)을 봐야 하는 이유**입니다.

### 3. 이상 탐지 (정상 트래픽만 학습)

| 모델 | ROC-AUC (무작위 / 블록) | 공격 재현율 (블록) |
|---|---:|---:|
| Isolation Forest | 0.673 / 0.634 | 5.3% |
| Autoencoder | 0.826 / 0.770 | 27.8% |

비지도 이상 탐지만으로는 공격 대부분을 놓칩니다. FTP/SSH 무차별 대입 공격은 규칙적인 트래픽이라 오토인코더 복원 오차가 오히려 정상보다 작습니다.
그래서 이 시스템은 **분류기로 공격 유형을 판단하고, 오토인코더 점수는 위험도 보정에 쓰는** 구조입니다.

### 4. 대시보드 시연

블록 분할 경량 RF로 테스트 구간 300건: 정답 일치율 **98.3%**, 서버 전체 처리 평균 **9.41ms**.

자세한 표(클래스별 지표, 시드별 값, 오탐률)와 해석, 그리고 시드 42 한 번으로 냈던 결론이 반복 실험에서 뒤집힌 과정은 [DEVLOG.md 4장](DEVLOG.md#4-실험-결과)에 있습니다.

---

## 시스템 구성

```
CIC-IDS2017 CSV ──> merge_cic.py ──> train.py ──> models_block/ (scaler, RF, MLP, Autoencoder, meta, 테스트 샘플)
                                         │
                                         └──> results*/ (지표 표, 그래프)

simulator.py ──POST /api/predict──┐
대시보드 공격 주입 버튼 ──POST /api/demo/inject──┤
                                  ▼
                       app.py (FastAPI): 표준화 → RF 분류 → AE 복원 오차 → 위험도·탐지 근거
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

### 바로 시연하기 (데이터 없이)

저장소에 학습된 `models_block/`이 포함되어 있어 데이터를 받지 않아도 시연할 수 있습니다. 터미널 2개에서:

```bash
uvicorn app:app --port 8000
python simulator.py --rate 2 --attack-ratio 0.4
```

브라우저에서 <http://127.0.0.1:8000> 을 엽니다.
- 시뮬레이터는 학습에 쓰지 않은 **테스트 구간 플로우**(`models_block/test_samples.csv`)만 보냅니다.
- 상단의 **공격 시나리오 주입** 버튼을 누르면 해당 공격 플로우 40건이 공격자 1명(203.0.113.66)에게서 몰려 오는 장면을 재생합니다. 실제 네트워크에 패킷을 보내지는 않습니다.
- 분류기를 MLP로 바꾸려면 `CLASSIFIER=mlp`, 다른 모델 폴더를 쓰려면 `MODELS_DIR=<폴더>` 환경 변수를 지정합니다.

### 처음부터 재현하기

1. [CIC-IDS2017 페이지](https://www.unb.ca/cic/datasets/ids-2017.html)에서 다운로드 양식을 작성한 뒤 `MachineLearningCSV.zip`(약 235MB)을 받아 `data/raw/`에 압축을 풉니다. CSV는 `MachineLearningCVE/` 하위 폴더에 풀립니다.

2. 병합 (요일별 CSV를 실제 기록 시간 순서로 이어 붙이고 대상 5개 클래스만 남김, 2,573,889행):
   ```bash
   python merge_cic.py --raw data/raw/MachineLearningCVE --out data/cic_ids2017_merged.csv
   ```

3. 학습 (RTX 3080 기준 실행당 약 2분 40초):
   ```bash
   # 기준 실험: 무작위 / 블록 분할
   python train.py --data data/cic_ids2017_merged.csv --max-per-class 50000
   python train.py --data data/cic_ids2017_merged.csv --max-per-class 50000 --split block --results-dir results_block --models-dir models_block

   # 서버용 경량 RF (models_block/ 을 덮어씀)
   python train.py --data data/cic_ids2017_merged.csv --max-per-class 50000 --split block --rf-trees 50 --rf-depth 10 --results-dir results_block_rf50 --models-dir models_block
   ```

4. 추가 실험:
   ```bash
   python tradeoff.py --data data/cic_ids2017_merged.csv --split block --results-dir results_block   # 지연 vs 성능
   python seed_summary.py                                                                             # 시드 반복 집계 (runs/ 의 결과 필요)
   python train.py --data data/cic_ids2017_merged.csv --max-per-class 0 --split block --results-dir results_full_block --models-dir runs/full_block/models   # 실제 비율
   ```

### Docker (미검증)

```bash
docker compose up --build
```

`models_block/`을 컨테이너에 연결합니다. 작업 환경에 Docker가 없어 빌드를 확인하지 못했습니다.

---

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| `POST` | `/api/predict` | 플로우 1건 → 공격 유형, 신뢰도, 위험도(0~100), 등급, 탐지 근거, 지연 시간 |
| `POST` | `/api/demo/inject` | 시연용: `{attack, count, rate}` 공격 플로우를 테스트 샘플에서 재생 |
| `GET` | `/api/dashboard-data` | 공격 유형별 건수, 위험 등급 건수, 최근 로그 50건, 위험도 추이, 통계, 주입 진행 상황 |
| `GET` | `/api/model-info` | 클래스, 피처 수, 분류기, 모델 폴더, 오토인코더 기준값, 분할 방식 |
| `GET` | `/healthz` | 상태 확인 |

피처 개수가 78개가 아니거나 NaN/Inf가 있으면 `422`, 주입이 진행 중인데 다시 요청하면 `409`를 반환합니다.

---

## 폴더 구성

| 경로 | 역할 |
|---|---|
| `ids_core.py` | 공통 모듈: 데이터 정제·분할, 표준화, 모델 정의, 위험도 계산, 모델 저장/불러오기 |
| `merge_cic.py` | CIC-IDS2017 요일별 CSV 병합 (실제 기록 시간 순서) |
| `train.py` | 학습 + 비교 실험 (A: LR / MLP / RF, B: Isolation Forest / Autoencoder) + 표·그래프 저장 |
| `tradeoff.py` | RF 트리 수·깊이별 지연 vs Macro F1 실험 |
| `seed_summary.py` | 시드 반복 결과 집계 (평균 ± 표준편차) |
| `app.py` | FastAPI 추론 서버 + 대시보드 + 공격 주입 |
| `simulator.py` | 테스트 구간 플로우를 서버로 계속 전송 |
| `static/dashboard.html` | 관제 화면 |
| `make_demo_data.py` | 합성 데모 데이터 생성 (코드 동작 확인용, 성능 수치로 사용 금지) |
| `models_block/` | **서버가 쓰는 모델** (블록 분할, 경량 RF + MLP + Autoencoder) |
| `models/` | 무작위 분할 모델 (비교용) |
| `results/`, `results_block/` | 기준 실험 지표 표와 그래프 (무작위 / 블록) |
| `results_block_rf50/` | 서버용 경량 RF 학습 결과 |
| `results_full_block/` | 전체 데이터(실제 비율) 결과 |
| `results_seeds.csv`, `runs/` | 시드 반복 결과 |
| `*.log` | 실제 실행 로그 |
| `DEVLOG.md` | 개발 로그 |

---

## 한계

- **실시간 캡처가 아니라 재생입니다.** 요약된 테스트 구간 플로우를 받아 판정합니다. 실제 감시로 가려면 패킷 캡처 → CICFlowMeter(같은 78개 피처) → `/api/predict` 연결이 필요합니다.
- **실제 비율에서는 헛경보가 많습니다.** 기준값 조정 같은 후처리가 필요합니다.
- 블록 분할도 같은 공격 세션의 뒷부분을 테스트한 것으로, 처음 보는 공격에 대한 평가는 아닙니다.
- 서버 전체 처리 평균 9.41ms로 지연 목표 안이지만 여유가 적습니다.
- 대시보드의 '탐지 근거'는 (RF 전역 중요도 × 표준화 편차 |z|) 간이 지표이며 SHAP 같은 개별 기여도가 아닙니다.
- 시뮬레이터의 출발지 IP는 무작위로 만든 값입니다.

---

## 데이터셋 인용

Iman Sharafaldin, Arash Habibi Lashkari, Ali A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
