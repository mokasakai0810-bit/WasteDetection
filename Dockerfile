# Production Dockerfile untuk Railway (24/7 Waste Classification API + Gatekeeper)
FROM python:3.12-slim

# Environment variables untuk optimasi TensorFlow & Python di container Linux
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    KERAS_HOME=/app/models/gatekeeper \
    PORT=8080

WORKDIR /app

# Dependensi sistem Linux yang dibutuhkan OpenCV, MediaPipe, dan TensorFlow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependensi Python terlebih dahulu agar memanfaatkan Docker layer cache
# MediaPipe dipasang dengan --no-deps agar tidak menarik jax/opencv-contrib GUI yang membebani RAM & image size
COPY requirements-railway.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-railway.txt \
    && pip install --no-cache-dir --no-deps mediapipe==0.10.21

# Salin source code backend dan model (.keras + gatekeeper weights)
COPY . .

# Pastikan direktori runtime tersedia
RUN mkdir -p uploads feedback_data

EXPOSE 8080

# 1 worker + 4 threads agar hemat RAM (TensorFlow + 2 model MobileNetV2) & responsif
CMD ["sh", "-c", "gunicorn --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:${PORT:-8080} app:app"]
