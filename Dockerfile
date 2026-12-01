FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# CPU 전용 PyTorch 를 먼저 설치 (이미지 크기 절감, ids_core 가 v1 오토인코더 정의 때문에 import), 나머지는 requirements 로 설치
# scikit-learn 은 모델(rf.joblib)을 저장한 버전과 같아야 함 -> 1.9.0 고정 (다르면 불러올 때 경고·오류 가능)
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt "scikit-learn==1.9.0"

COPY ids_core.py app.py simulator.py ./
COPY static ./static

# models_v2/ 는 이미지에 넣지 않고 docker-compose 의 볼륨으로 연결 (먼저 train_v2.py 로 학습해야 함)
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
