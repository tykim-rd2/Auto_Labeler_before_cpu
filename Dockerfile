# 1. PyTorch 이미지를 기반으로 합니다.
FROM pytorch/pytorch:2.7.1-cuda11.8-cudnn9-devel

# 2. 필요한 패키지 설치 및 환경 설정
ENV DEBIAN_FRONTEND=noninteractive
# git 패키지를 추가하여 설치
RUN apt-get update && apt-get install -y libgl1-mesa-glx libglib2.0-0 git && rm -rf /var/lib/apt/lists/*

# 3. 작업 디렉토리를 설정합니다.
WORKDIR /app

# 4. requirements.txt 및 wheels를 사용하여 의존성을 설치합니다.
COPY requirements.txt .
COPY wheels/ /app/wheels/
RUN pip install --no-cache-dir --find-links /app/wheels -r requirements.txt

# 5. 호스트의 src 디렉토리 내용을 컨테이너의 /app/src 디렉토리로 복사합니다.
COPY src /app/src

# YOLOE 프로젝트를 이미지 내부로 복사
COPY yoloe /app/yoloe

# ultralytics 소스를 다른 디렉토리에 복사하고 개발 모드로 설치합니다.
COPY ultralytics /app/ultralytics_source
RUN pip install -e /app/ultralytics_source
ENV YOLO_CONFIG_DIR=/app/ultralytics_config

# CLIP을 OpenAI의 공식 GitHub 저장소에서 설치
RUN pip install --no-cache-dir "git+https://github.com/openai/CLIP.git"

# 모델 가중치 파일을 복사합니다.
COPY UNPAVED_BASE_WEIGHT/weights/yoloe11l-pf-seg.pt /app/yoloe11l-pf-seg.pt

# 6. uvicorn 서버를 실행합니다.
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
