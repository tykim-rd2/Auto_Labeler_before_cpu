#!/bin/bash

# Stop and remove existing container if it exists
#docker stop auto_labeler_v3 2>/dev/null
#docker rm auto_labeler_v3 2>/dev/null

# Run with docker
# docker run -it -d --ipc=host --gpus all \
#   -v /DATA/:/DATA/ \
#   -v /home/tykim/workspace/project/Auto_Labeler/:/app \
#   -v /home/tykim/workspace/project/Auto_Labeler/src/models/sam2/checkpoints:/app/src/models/sam2/checkpoints \
#   -v /home/tykim/workspace/project/Auto_Labeler/src/models/sam2/sam2/configs:/app/src/models/sam2/sam2/configs \
#   -e PYTHONPATH=/app \
#   -e CUDA_VISIBLE_DEVICES=0 \
#   -e YOLO_CONFIG_DIR=/app/ultralytics_config \
#   --name auto_labeler_v3 \
#   -p 8000:8000 \
#   auto-labeler:v0.03

# Check container status
#echo "Container status:"
#docker ps -a | grep auto_labeler_v3



# # 1. CUDA 지원을 위한 베이스 이미지 선택
# FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# # 2. 작업 디렉토리 설정
# WORKDIR /app

# # 3. 시스템 패키지 설치
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     git \
#     libgl1-mesa-glx \
#     libglib2.0-0 \
#     build-essential \
#     python3-dev \
#     libgl1 \
#     libsm6 \
#     libxext6 \
#     libxrender-dev \
#     && rm -rf /var/lib/apt/lists/*

# # 4. 기본 Python 패키지 설치
# RUN pip install --no-cache-dir \
#     'numpy>=1.24.3' \
#     'pillow>=9.4.0' \
#     'matplotlib>=3.7.1'

# # 5. CV 관련 패키지 설치
# RUN pip install --no-cache-dir \
#     'opencv-python>=4.8.0.74' \
#     'einops>=0.7.0' \
#     'timm>=0.9.12'

# # 6. SAM2 의존성 패키지 설치
# RUN pip install --no-cache-dir \
#     'hydra-core>=1.3.2' \
#     'av>=10.0.0' \
#     'onnx>=1.15.0' \
#     'onnxruntime-gpu>=1.16.3'

# # 7. 소스 코드와 모델 가중치 복사
# COPY src /app/src

# # 8. SAM2 설치
# WORKDIR /app/src/models/sam2
# RUN pip install -e .
# WORKDIR /app

# # 9. requirements_v0.02.txt 복사 및 설치
# COPY requirements_v0.02.txt .
# RUN pip install --no-cache-dir -r requirements_v0.02.txt

# # 10. ultralytics 설치
# RUN pip install ultralytics
# ENV YOLO_CONFIG_DIR=/app/ultralytics_config

# # 11. SAM2 모델 가중치와 설정 파일 준비
# RUN mkdir -p /app/src/models/sam2/checkpoints /app/src/models/sam2/sam2/configs/sam2.1
# COPY src/models/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml /app/src/models/sam2/sam2/configs/sam2.1/
# COPY src/models/sam2/checkpoints/sam2.1_hiera_large.pt /app/src/models/sam2/checkpoints/

# # 12. 환경 변수 설정
# ENV PYTHONPATH=/app
# ENV CUDA_VISIBLE_DEVICES=0

# # 13. FastAPI 서버 실행
# CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"] 




# Stop and remove existing container if it exists
echo "Cleaning up existing containers..."
docker stop auto_labeler_v3 2>/dev/null || true
docker rm auto_labeler_v3 2>/dev/null || true

# Create cache directory
mkdir -p $(pwd)/cache/images

echo "Starting Auto Labeler API v0.03..."

docker run -it -d --ipc=host \
  --name auto_labeler_v3 \
  --gpus all \
  -p 8000:8000 \
  -w /app \
  -v /DATA/:/DATA/ \
  -v /home/ailab/workspace/tykim/project/Auto_Labeler/:/app \
  -v /home/ailab/workspace/tykim/project/Auto_Labeler/src/models/sam2/checkpoints:/app/src/models/sam2/checkpoints \
  -v /home/ailab/workspace/tykim/project/Auto_Labeler/src/models/sam2/sam2/configs:/app/src/models/sam2/sam2/configs \
  -v $(pwd)/cache:/app/cache \
  -e PYTHONPATH=/app \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e IMAGE_CACHE_DIR=/app/cache/images \
  -e MAX_CACHE_SIZE_GB=10.0 \
  -e MAX_FILE_SIZE_MB=100.0 \
  -e CACHE_CLEANUP_THRESHOLD=0.8 \
  -e DOWNLOAD_TIMEOUT=60 \
  -e CACHE_ENABLED=true \
  -e API_VERSION=v0.03 \
  tykimdocker/auto_labeler_api:gpu-v0.01 \
  sh -c "
    echo 'Running import diagnostics...'
    cd /app && python diagnose_imports.py
    echo ''
    echo 'Starting FastAPI server...'
    cd /app && python -m uvicorn src.main:app --host 0.0.0.0 --port 8000 --log-level info
  "

# Wait for container to start and show status
sleep 3
echo ""
echo "Container Status:"
docker ps | grep auto_labeler_v3

echo ""
echo "Recent Container Logs:"
docker logs --tail 15 auto_labeler_v3

echo ""
echo "API Endpoints:"
echo "  - Main API: http://localhost:8000"
echo "  - Swagger Docs: http://localhost:8000/docs"
echo "  - Health Check: http://localhost:8000/health"