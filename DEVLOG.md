# 개발 로그 (DEVLOG)

인공지능 모델실습 기말 대체 과제 **「AI 기반 실시간 네트워크 침입 탐지(IDS) 대시보드」** 의 진행 기록입니다.
무엇을 했는지, 어디서 막혔고 어떻게 풀었는지, 코드를 왜 고쳤는지를 날짜순으로 남깁니다.
성능 수치는 모두 **실제 CIC-IDS2017 데이터로 이 저장소의 코드를 실행해 얻은 값**이며, 합성 데이터 결과는 싣지 않았습니다.

---

## 1. 현재 상태 (2026-11-19 기준)

| 항목 | 상태 | 근거 |
|---|---|---|
| 데이터 병합 (`merge_cic.py`) | ✅ 완료 | 2,573,889행, 라벨별 개수가 공개 통계와 일치 |
| 실험 A: 공격 유형 분류 (LR / MLP / RF) | ✅ 완료 | `results/`, `results_block/` |
| 실험 B: 이상 탐지 (Isolation Forest / Autoencoder) | ✅ 완료 | `anomaly_summary.csv` |
| 무작위 분할 vs 시간 순서 블록 분할 비교 | ✅ 완료 | 두 결과 폴더 |
| FastAPI 추론 서버 + 대시보드 시연 | ✅ 완료 | 테스트 구간 300건 전송, [`docs/dashboard_demo.png`](docs/dashboard_demo.png) |
| 대시보드 UI 개선 (그래프·색 체계·다크/라이트) | ✅ 완료 | 6-3장 |
| 입력 검증 (잘못된 요청 → 422) | ✅ 확인 | 아래 5장 |
| Docker 빌드·실행 | ⚠️ 미검증 | 작업 환경에 Docker가 없어 빌드해 보지 못함 |
| 추론 지연 목표 10ms 미만 | ❌ 미달 (RF) | RF 13.15ms, LR·MLP는 1ms 미만 |
| 여러 시드 반복 실험 | ⬜ 미실시 | 시드 42 한 번만 실행 |

---

## 2. 타임라인

| 날짜 | 내용 |
|---|---|
| ~2026-11-19 | 코드 골격, 중간점검 보고서, 발표 자료 작성. 합성 데이터로 학습→서버→대시보드 흐름만 점검 |
| 2026-11-19 | 실습 PC(RTX 3080)에서 실제 CIC-IDS2017 다운로드·병합·학습, 파일 순서 버그 수정, 대시보드 시연, 이 로그 작성 |

---

## 3. 데이터 준비

- **데이터셋**: CIC-IDS2017, `MachineLearningCSV.zip` (235MB, 요일별 CSV 8개, 피처 78개 + Label)
- **받는 곳**: <https://www.unb.ca/cic/datasets/ids-2017.html> 에서 다운로드 양식 작성 후 받음
- **탐지 대상 5개 클래스**: BENIGN, DDoS, PortScan, FTP-Patator, SSH-Patator

병합 결과 (`merge_cic.py`, 실제 시간 순서로 정렬):

| 파일 (기록 순서) | 행 수 | 라벨 |
|---|---:|---|
| Monday | 529,918 | BENIGN |
| Tuesday | 445,909 | BENIGN 432,074 · FTP-Patator 7,938 · SSH-Patator 5,897 |
| Wednesday | 440,031 | BENIGN (DoS 계열은 대상 외라 제외) |
| Thursday-Morning-WebAttacks | 168,186 | BENIGN |
| Thursday-Afternoon-Infilteration | 288,566 | BENIGN |
| Friday-Morning | 189,067 | BENIGN |
| Friday-Afternoon-PortScan | 286,467 | PortScan 158,930 · BENIGN 127,537 |
| Friday-Afternoon-DDos | 225,745 | DDoS 128,027 · BENIGN 97,718 |
| **합계** | **2,573,889** | |

`train.py` 정제 단계: 결측/무한대 제거 → 2,571,981행, 완전 중복 제거 → **2,322,915행**.
학습 시간 절약을 위해 클래스당 최대 50,000행(`--max-per-class 50000`)을 사용했습니다.
중복 제거 후 FTP-Patator는 5,931행, SSH-Patator는 3,219행만 남습니다 (원본의 75%, 55%).

---

## 4. 실험 결과

환경: Windows 11, RTX 3080 (10GB), Python 3.12.13, PyTorch 2.6.0+cu124, scikit-learn 1.9.0, pandas 3.0.5, 시드 42.
학습 127,320행 / 테스트 31,830행. 실행 시간은 분할마다 약 2분 40초.

### 4-1. 실험 A: 공격 유형 분류

| 모델 | 무작위 분할 Macro F1 | 무작위 정확도 | **블록 분할 Macro F1** | 블록 정확도 | 추론 지연 중앙값 / p95 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 97.15% | 98.55% | 97.02% | 98.66% | 0.41 / 0.82 ms |
| MLP | 99.14% | 99.28% | **99.19%** | **99.37%** | 0.61 / 0.98 ms |
| Random Forest | **99.98%** | **99.97%** | 98.58% | 98.84% | 13.15 / 17.18 ms |

블록 분할 Random Forest 클래스별 결과:

| 클래스 | Precision | Recall | F1 | 테스트 수 |
|---|---:|---:|---:|---:|
| BENIGN | 98.81% | 97.49% | 98.15% | 10,000 |
| DDoS | 97.54% | 99.73% | 98.63% | 10,000 |
| PortScan | 100.00% | 99.62% | 99.81% | 10,000 |
| FTP-Patator | 100.00% | 98.90% | 99.45% | 1,187 |
| SSH-Patator | 100.00% | 93.94% | 96.88% | 644 |

해석:
- 무작위 분할에서는 RF가 사실상 100%이지만, 시간 순서 블록 분할에서는 **RF만 1.4%p 떨어지고 MLP가 1위**가 됩니다. 같은 공격 세션의 비슷한 플로우가 학습·테스트 양쪽에 섞이면 RF가 이를 외워 점수가 부풀 수 있다는 근거입니다.
- 블록 분할 RF의 주된 오류는 **정상 251건(2.5%)을 DDoS로 오판**한 것과 **SSH-Patator 6.1% 놓침**입니다.
- 지연 시간은 요청 1건·스레드 1개 기준입니다. RF(트리 100개, 깊이 20)는 목표인 10ms를 넘었습니다.

### 4-2. 실험 B: 이상 탐지 (정상 트래픽만 학습, 기준값 = 정상 학습 데이터 점수의 95백분위)

| 모델 | 분할 | ROC-AUC | PR-AUC | Precision | Recall | F1 | 정상 오탐률 |
|---|---|---:|---:|---:|---:|---:|---:|
| Isolation Forest | 무작위 | 0.6517 | 0.7684 | 76.22% | 7.87% | 14.27% | 5.36% |
| Autoencoder | 무작위 | 0.8240 | 0.8887 | 92.70% | 29.78% | 45.08% | 5.12% |
| Isolation Forest | 블록 | 0.6251 | 0.7313 | 55.95% | 5.21% | 9.54% | 8.96% |
| Autoencoder | 블록 | 0.7569 | 0.8235 | 84.29% | 28.74% | 42.86% | 11.69% |

공격 유형별 재현율 (Autoencoder, 무작위 / 블록): DDoS 62.85% / 56.97%, PortScan 2.15% / 5.72%, FTP-Patator 0.17% / 0.42%, SSH-Patator 0.00% / 0.00%

해석:
- 비지도 이상 탐지만으로는 공격 대부분을 놓칩니다. DDoS만 절반 이상 잡힙니다.
- 복원 오차 분포(`results_block/figures/fig_ae_distribution.png`)를 보면 FTP/SSH 무차별 대입 공격은 **오차가 정상보다 오히려 작고 한 값에 몰려 있습니다.** 반복적·규칙적인 트래픽이라 오토인코더가 쉽게 복원합니다. "정상과 다르게 생긴 것"을 찾는 방식은 "정상처럼 생긴 공격"을 놓친다는 뜻이고, 지도학습 분류기와 함께 써야 하는 이유입니다.
- 정상 오탐률 5% 근처는 기준값을 95백분위로 잡은 **설정의 결과**이지 모델 성능이 아닙니다. 블록 분할에서 9~12%로 오른 것은 테스트 구간(주로 금요일) 정상 트래픽의 분포가 학습 구간과 달라졌기 때문으로 보입니다.

### 4-3. 목표 대비

중간점검 때 세운 목표(98.5%, 97.5%, 98.0%, 지연 10ms 미만)는 위 표의 해당 지표와 비교해 보고서 4장에 기록합니다.
지연 목표는 RF로는 달성하지 못했고(13.15ms), 서버 내부 측정 평균도 13.26ms였습니다.

---

## 5. 대시보드 시연

- 서버: `uvicorn app:app --port 8000` (모델 폴더 `models/` = 무작위 분할로 학습한 모델)
- 시뮬레이터: `python simulator.py --count 300 --rate 20 --attack-ratio 0.4 --seed 0`
  - 학습에 쓰지 않은 **테스트 구간 플로우**만 전송 (`models/test_samples.csv`)
  - 출발지 IP는 시뮬레이터가 무작위로 만든 값이고, 목적지 포트·피처는 실제 데이터 값입니다.

결과: 300건 전송, 시연 정답 일치율 **100%**, 서버 내부 평균 추론 지연 **13.26ms**
(BENIGN 182 / DDoS 32 / PortScan 43 / FTP-Patator 30 / SSH-Patator 13)

![대시보드 시연 화면 (다크 모드)](docs/dashboard_demo.png)

라이트 모드: [`docs/dashboard_light.png`](docs/dashboard_light.png). 위 캡처는 6-3의 UI 개선 이후 화면입니다. 캡처용 headless 브라우저가 같은 PC에서 함께 돌아 지연 값이 평소(약 13ms)보다 높게 찍혔습니다.

API 점검:

| 요청 | 결과 |
|---|---|
| `GET /healthz` | `{"status":"ok"}` |
| `GET /api/model-info` | 클래스 5개, 피처 78개, AE 기준값 0.2788, split=random |
| `POST /api/predict` 피처 3개만 전송 | **422** (피처 길이 검사) |
| `POST /api/predict` 필수 필드 누락 | **422** (pydantic 검증) |

시연 일치율 100%는 무작위 분할 모델로 같은 분할의 테스트 샘플을 넣은 결과입니다. 4장의 블록 분할 결과가 더 보수적인 성능 추정입니다.

---

## 6. 수정 기록

### 6-1. `merge_cic.py`: 같은 요일 안의 파일 순서가 시간 순서와 반대였음 (2026-11-19)

**문제**: 요일만 기준으로 정렬하고, 같은 요일 안에서는 파일 이름 알파벳순으로 정렬했습니다.
그 결과 실제 병합 순서가 다음과 같았습니다.

- 목요일: `Afternoon-Infilteration` → `Morning-WebAttacks` (오후가 먼저)
- 금요일: `Afternoon-DDos` → `Afternoon-PortScan` → `Morning` (실제 순서의 정반대)

`--split block`은 "기록 순서상 앞 80% 학습, 뒤 20% 테스트"이므로, 이 상태로는 README의 "시간 순서 블록 분할"이라는 설명이 틀립니다. 특히 BENIGN의 테스트 구간이 금요일 오전이 됩니다.

**수정**: CIC-IDS2017 일정(오전 → 오후, 금요일 오후는 PortScan 13:55 → DDoS 15:56)대로 정렬 키를 추가했습니다.

```python
PARTS = ["morning", "afternoon-infilteration", "afternoon-portscan", "afternoon-ddos", "afternoon"]

def day_key(path):
    name = os.path.basename(path).lower()
    part = next((j for j, p in enumerate(PARTS) if f"-{p}" in name), -1)
    ...
    return (i, part, name)
```

**확인**: 수정 후 정렬 결과 Monday → Tuesday → Wednesday → Thursday-Morning → Thursday-Afternoon → Friday-Morning → Friday-Afternoon-PortScan → Friday-Afternoon-DDos. 4장의 결과는 모두 수정 후 데이터로 얻은 값입니다.

### 6-2. 실행 경로: CSV가 하위 폴더에 풀림

`MachineLearningCSV.zip`을 풀면 CSV가 `MachineLearningCVE/` 하위 폴더에 들어갑니다. `merge_cic.py`는 하위 폴더를 찾지 않으므로 경로를 그 폴더로 지정해야 합니다 (README 실행 순서에 반영).

### 6-3. 관제 대시보드 UI 전면 개선 (2026-11-19)

**문제**: 첫 버전은 숫자 카드 나열, 단색 선 그래프 하나, 로그 표뿐이었습니다. 공격 유형과 위험 등급이 모두 글자로만 구분되어 한눈에 상황을 읽기 어려웠고, 디자인 완성도도 낮았습니다.

**수정** (`static/dashboard.html`, `app.py`):

| 영역 | 이전 | 이후 |
|---|---|---|
| 상단 | 제목 + 연결 상태 글자 | 브랜드(ObserverPacket), 실시간 표시등, 일시정지·다크/라이트 전환, 모델 정보 칩 |
| 핵심 지표 | 클래스별 건수 카드 8개 | 처리량(초당 건수·가동 시간), 공격 판정 비율, 위험 경보, 평균 지연(목표 대비 아이콘), 정답 일치율 5개로 압축 |
| 위험도 추이 | 단색 선 + 점선 2개 | 축 눈금, 주의·위험 구간 배경색, 경보 지점 강조 점, 마우스를 올리면 해당 플로우 정보 툴팁 |
| 탐지 유형 분포 | 없음 (카드 숫자만) | 유형별 고정 색 막대 + 건수·비율 |
| 위험 등급 | 없음 | 안전/주의/위험 비율 막대, 등급별 건수, 최근 위험 경보 4건 |
| 추론 지연 | 평균 숫자만 | 건별 지연 추이 + 목표 10ms 기준선, 중앙값·p95·최대·목표 초과 비율 |
| 탐지 근거 | 표 안의 긴 글자 | 최근 공격 판정에 자주 나온 피처 순위 막대, 표 안에서는 피처별 칩 |
| 로그 표 | 글자 나열 | 유형 색 점, 위험도 미니 막대, 등급 배지(아이콘+글자), 새로 들어온 행 강조, 전체/공격만/주의·위험만 필터 |

색 원칙:
- **공격 유형(식별)과 위험 등급(상태)은 서로 다른 색 체계**를 씁니다. 빨강·노랑·초록은 등급에만 쓰고, 공격 유형은 파랑(DDoS)·주황(PortScan)·청록(FTP)·황토(SSH), 정상은 회색입니다.
- 공격 유형 4색은 색약(적록·청황) 시뮬레이션에서도 인접한 색끼리 구분되는지 검증 스크립트로 확인했습니다 (다크·라이트 모두 통과).
- 등급은 색만으로 구분하지 않도록 아이콘 모양(원·삼각형·팔각형)과 글자를 함께 표시합니다.
- 지연 그래프의 세로축은 p95 기준으로 잡아, 튀는 값 하나가 축을 키워 나머지를 바닥에 깔지 않게 했습니다.

`app.py`의 `/api/dashboard-data`에는 위험 등급 누적 건수(`severity_counts`)와 가동 시간(`uptime_s`)을 추가했습니다.
외부 차트 라이브러리나 CDN 없이 SVG로 직접 그려, 인터넷이 없는 발표장에서도 그대로 동작합니다.

---

## 7. 시행착오 · 트러블슈팅

| # | 상황 | 원인 | 해결 |
|---|---|---|---|
| 1 | 기본 Python에서 `import torch` 실패 | Anaconda base에 OpenMP 런타임(libiomp5md.dll)이 중복 로드 | 위험한 우회(`KMP_DUPLICATE_LIB_OK`) 대신 GPU용 PyTorch가 있는 별도 conda 환경 사용 |
| 2 | 그 환경에 `fastapi`, `uvicorn` 없음 | 미설치 | pip로 설치 |
| 3 | CIC-IDS2017 직접 링크 다운로드 실패 | 공식 링크가 다운로드 양식 페이지로 리디렉션됨 | 양식 작성 후 브라우저로 직접 다운로드 |
| 4 | `merge_cic.py`가 CSV를 못 찾을 수 있음 | zip 안 하위 폴더 `MachineLearningCVE/` | `--raw data/raw/MachineLearningCVE` 지정 |
| 5 | 블록 분할이 시간 순서가 아님 | 같은 요일 파일이 알파벳순 정렬 | 6-1 수정 |
| 6 | 대시보드 캡처 파일이 생기지 않음 | Git Bash에서 Edge headless 실행 시 오류 없이 끝나지만 파일이 없음 (원인 미확인, 실행기가 먼저 반환된 것으로 추정) | PowerShell `Start-Process -Wait`로 실행해 해결 |
| 7 | Docker 빌드 확인 불가 | 작업 환경에 Docker 데몬 없음 | 미검증으로 명시 |

---

## 8. 한계

1. **테스트 클래스 비율이 실제와 다릅니다.** 클래스당 5만 행으로 줄여 테스트의 정상 비율이 31%입니다(실제 데이터는 약 88%). 실제 환경에서는 오탐 건수가 더 많고 Precision이 더 낮을 수 있습니다.
2. **블록 분할도 "처음 보는 공격"은 아닙니다.** 공격마다 기록 세션이 하나뿐이라, 블록 테스트는 같은 공격 세션의 뒷부분입니다. 또 이 CSV에는 타임스탬프 열이 없어 파일 안의 행이 정확히 시간순인지 확인하지 못했습니다.
3. **시드가 하나입니다.** 모델 간 차이가 1%p 미만이면 우연일 수 있습니다.
4. **탐지 근거는 간이 지표입니다.** 대시보드의 '탐지 근거'는 (RF 전역 중요도 × 표준화 편차 |z|)로, SHAP 같은 개별 기여도가 아닙니다.
5. **CIC-IDS2017 자체의 한계.** 2017년 실험망에서 만든 데이터라 현재 실제 트래픽과 다를 수 있습니다.

---

## 9. 재현 방법

```bash
# 환경: Python 3.12, CUDA 지원 PyTorch
pip install -r requirements.txt

# 1) 데이터: MachineLearningCSV.zip 을 data/ 에 두고 data/raw/ 에 압축 해제
python merge_cic.py --raw data/raw/MachineLearningCVE --out data/cic_ids2017_merged.csv

# 2) 학습 (분할 2종)
python train.py --data data/cic_ids2017_merged.csv --max-per-class 50000
python train.py --data data/cic_ids2017_merged.csv --max-per-class 50000 --split block --results-dir results_block --models-dir models_block

# 3) 시연 (터미널 2개)
uvicorn app:app --port 8000
python simulator.py --rate 2 --attack-ratio 0.4
# 브라우저: http://127.0.0.1:8000
```

데이터 파일(`data/`)은 용량 때문에 저장소에 올리지 않습니다 (`.gitignore`).

---

## 10. 남은 일

- [ ] 보고서 4장 · 발표 9장 빈칸에 4장 수치 기입
- [ ] RF 트리 수를 줄였을 때 지연·정확도 변화 측정 (10ms 목표 재도전)
- [ ] 시드 3개 이상 반복해 모델 간 차이의 안정성 확인
- [ ] (선택) 클래스당 상한 없이 전체 데이터로 학습해 실제 비율에서의 Precision 확인
- [ ] (선택) Docker 빌드 검증

---

## 11. 생성형 AI 활용 내역

| 도구 | 사용한 곳 | 사람이 확인·결정한 것 |
|---|---|---|
| Claude (claude.ai) | 코드 골격(`train.py`, `app.py`, `ids_core.py` 등), 중간점검 보고서·발표 자료 초안 | 주제 선정, 목표 설정, 보고서 내용 검토 |
| Claude Code (Claude Opus 5.5) | 실습 PC에서 데이터 병합·학습·시연 실행, `merge_cic.py` 정렬 버그 발견·수정, 결과 해석 초안, 이 개발 로그 작성 | 실행 결과 확인, 최종 해석과 발표 내용 |

---

## 참고

- 데이터셋 인용: Iman Sharafaldin, Arash Habibi Lashkari, Ali A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018.
