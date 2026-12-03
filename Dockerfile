FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# 서버에는 scikit-learn·NumPy 만 필요 (PyTorch·LightGBM 은 비교 실험 전용이라 넣지 않음)
COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

COPY ids_serving.py app.py simulator.py ./
COPY static ./static

# models_v2/ 는 이미지에 넣지 않고 docker-compose 의 볼륨으로 연결 (먼저 train_v2.py 로 학습해야 함)
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
