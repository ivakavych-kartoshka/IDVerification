# Dockerfile cho AI eKYC service (Port 8001 local Docker, hoặc PORT=7860 trên HF Space).
FROM python:3.11-slim-bookworm

# Thư viện hệ thống tối thiểu cho opencv / mediapipe / onnxruntime / healthcheck.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        libegl1 \
        libgles2 \
        libgomp1 \
        ffmpeg \
        libsm6 \
        libxext6 \
        curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONIOENCODING=utf-8 \
    HF_HUB_DISABLE_XET=1 \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=8001

WORKDIR /app

# 1) torch CPU-only trước (tránh kéo bản CUDA ~2.5GB).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

# 2) Runtime deps còn lại (RapidOCR + InsightFace/ONNX + MediaPipe).
COPY requirements-docker.txt ./requirements-docker.txt
RUN pip install -r requirements-docker.txt

# 3) Code + model weights (models/ được track trong git, ~22MB).
COPY app ./app
COPY models ./models

# User uid 1000 (tương thích cả local Docker và HF Space).
RUN useradd -m -u 1000 user \
    && mkdir -p /home/user/.cache/huggingface /home/user/.insightface \
    && chown -R user:user /app /home/user

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/healthz" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8001} --timeout-keep-alive 75 --workers 1"]
