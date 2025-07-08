# Auto Labeling API (v0.0.1)

이 프로젝트는 이미지 자동 라벨링을 위한 FastAPI 기반의 API 서버입니다. YOLO 모델을 사용하여 이미지 내 객체를 탐지하고, 경계 상자(bounding box)와 세그멘테이션 마스크(segmentation mask) 정보를 JSON 형식으로 반환합니다.

## 주요 기능

- 이미지 URL을 통한 실시간 객체 탐지 및 세그멘테이션
- 요청 시 특정 클래스에 대한 필터링 기능
- 탐지 결과(클래스, 신뢰도, 경계 상자, 마스크 폴리곤) 반환
- Docker 및 Docker Compose를 이용한 간편한 배포 및 실행 환경

## 기술 스택

- **Framework**: FastAPI
- **AI Model**: YOLO (ultralytics)
- **Language**: Python 3
- **Deployment**: Docker, Docker Compose

## 프로젝트 구조

```
.
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
├── src
│   ├── main.py             # FastAPI 앱 진입점
│   ├── model_loader.py     # YOLO 모델 로딩 및 관리
│   └── api
│       └── v1
│           ├── endpoints
│           │   └── image.py  # 이미지 추론 API 엔드포인트
│           └── schemas
│               └── ...
└── ...
```

## 설정 및 실행 방법

이 프로젝트는 Docker를 사용하여 실행하는 것을 권장합니다.

1.  **Git 저장소 복제** (필요시)
    ```bash
    git clone <your-repository-url>
    cd auto_labeling
    ```

2.  **Docker Compose를 이용한 빌드 및 실행**
    `docker-compose.yml` 파일이 있는 프로젝트 루트 디렉토리에서 아래 명령어를 실행합니다.
    ```bash
    docker-compose up -d --build
    ```

3.  **서버 확인**
    서버는 기본적으로 `http://localhost:8000` 에서 실행됩니다. 웹 브라우저나 API 클라이언트에서 `http://localhost:8000/docs` 로 접속하여 자동 생성된 API 문서를 확인할 수 있습니다.

## API 엔드포인트

### 이미지 추론

- **POST** `/api/v1/image/inference`
- **설명**: 전달된 이미지 URL에 대해 객체 탐지 추론을 수행하고 결과를 반환합니다.
- **Request Body**:
    ```json
    {
      "imageUrl": "https://path/to/your/image.jpg",
      "classes": ["person", "car"]
    }
    ```
    - `imageUrl` (str): 분석할 이미지의 URL.
    - `classes` (List[str], optional): 탐지할 객체 클래스 목록. 비어있거나 생략 시 모델이 지원하는 모든 클래스를 대상으로 합니다.

- **Success Response (200 OK)**:
    ```json
    {
      "detections": [
        {
          "class_name": "car",
          "confidence": 0.92,
          "bbox": [150, 200, 450, 500],
          "mask_polygon": [[250, 200], [252, 202], ... ]
        }
      ],
      "total_objects": 1,
      "model_info": {
        "classes": ["person", "bicycle", "car", ...],
        "device": "cuda:0"
      }
    }
    ```

### 사용 예시 (cURL)

```bash
curl -X POST "http://localhost:8000/api/v1/image/inference" \
-H "Content-Type: application/json" \
-d '{
  "imageUrl": "https://ultralytics.com/images/bus.jpg",
  "classes": ["person", "bus"]
}'
``` 