# 1. 가볍고 안정적인 Python 이미지를 기반으로 합니다.
FROM python:3.11-slim

# 2. 작업 디렉토리를 설정합니다.
WORKDIR /app

# 3. 필요한 시스템 패키지를 설치합니다.
# - git: git+https repo (CLIP)를 설치하기 위해 필요
# - libgl1-mesa-glx: OpenCV 의존성
# - libglib2.0-0: OpenCV의 glib 의존성
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 4. requirements_v0.02.txt를 복사하고 CPU 버전에 맞는 의존성을 설치합니다.
COPY requirements_v0.02.txt .
# PyTorch CPU 버전을 위해 --extra-index-url을 추가하고, 나머지 패키지는 PyPI에서 설치합니다.
RUN pip install --no-cache-dir -r requirements_v0.02.txt --extra-index-url https://download.pytorch.org/whl/cpu

# 5. 소스 코드와 모델 가중치를 복사합니다.
COPY src /app/src
COPY yoloe /app/yoloe
COPY UNPAVED_BASE_WEIGHT /app/UNPAVED_BASE_WEIGHT
COPY UNPAVED_BASE_WEIGHT/yoloe11l-pf-seg.pt /app/yoloe11l-pf-seg.pt

# 6. ultralytics를 PyPI에서 설치합니다.
RUN pip install ultralytics
ENV YOLO_CONFIG_DIR=/app/ultralytics_config

# 7. FastAPI 서버를 실행합니다.
ENV PYTHONPATH=/app
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"] 