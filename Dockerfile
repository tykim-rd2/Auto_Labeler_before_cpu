# 1. CUDA 지원을 위한 베이스 이미지 선택
#FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime
FROM 
# 2. 작업 디렉토리 설정
WORKDIR auto_labeling-api:cpu-latest

# 3. 시스템 패키지 설치
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    libgl1-mesa-glx \
    libglib2.0-0 \
    build-essential \
    python3-dev \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# 4. 기본 Python 패키지 설치
RUN pip install --no-cache-dir \
    'numpy>=1.24.3' \
    'pillow>=9.4.0' \
    'matplotlib>=3.7.1'

# 5. CV 관련 패키지 설치
RUN pip install --no-cache-dir \
    'opencv-python>=4.8.0.74' \
    'einops>=0.7.0' \
    'timm>=0.9.12'

# 6. SAM2 의존성 패키지 설치
RUN pip install --no-cache-dir \
    'hydra-core>=1.3.2' \
    'av>=10.0.0' \
    'onnx>=1.15.0' \
    'onnxruntime-gpu>=1.16.3'

# 7. 소스 코드와 모델 가중치 복사
COPY src /app/src

# 8. SAM2 설치
ENV SAM2_BUILD_CUDA=0
ENV SAM2_BUILD_ALLOW_ERRORS=1
WORKDIR /app/src/models/sam2
RUN pip install --no-cache-dir -e .
WORKDIR /app

# 9. requirements.txt 복사 및 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 10. ultralytics 설치
RUN pip install ultralytics
ENV YOLO_CONFIG_DIR=/app/ultralytics_config

# 11. SAM2 모델 가중치와 설정 파일 준비
RUN mkdir -p /app/src/models/sam2/checkpoints /app/src/models/sam2/sam2/configs/sam2.1
COPY src/models/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml /app/src/models/sam2/sam2/configs/sam2.1/
#COPY src/models/sam2/checkpoints/sam2.1_hiera_large.pt /app/src/models/sam2/checkpoints/
COPY src/models/sam2/checkpoints/ /app/src/models/sam2/checkpoints/
WORKDIR /app/src/models/sam2/checkpoints/
#sh download_ckpts.sh
RUN sh download_ckpts.sh


# 12. 환경 변수 설정
WORKDIR /app
ENV PYTHONPATH=/app:/app/src/models/sam2
ENV CUDA_VISIBLE_DEVICES=0

# 13. FastAPI 서버 실행
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"] 