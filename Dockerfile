FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# CPU 전용 PyTorch 를 먼저 설치 (이미지 크기 절감), 나머지는 requirements 로 설치
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY ids_core.py app.py simulator.py ./
COPY static ./static

# models/ 는 이미지에 넣지 않고 docker-compose 의 볼륨으로 연결 (먼저 train.py 로 학습해야 함)
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
