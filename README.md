# Auto Labeling API (v0.03)

이 프로젝트는 이미지 자동 라벨링을 위한 FastAPI 기반의 API 서버입니다. YOLO와 SAM2 모델을 사용하여 이미지 내 객체를 탐지하고, 경계 상자(bounding box)와 세그멘테이션 마스크(segmentation mask) 정보를 JSON 형식으로 반환합니다.

## 주요 기능

- 이미지 URL을 통한 실시간 객체 탐지 및 세그멘테이션
- 요청 시 특정 클래스에 대한 필터링 기능
- 탐지 결과(클래스, 신뢰도, 경계 상자, 마스크 폴리곤) 반환
- **API v1, v2, v3 버전 지원**
- **SAM2 기반 interactive segmentation** ⭐ **NEW**
- **기존 polygon 영역 회피 기능** ⭐ **NEW**
- Docker 및 Docker Compose를 이용한 간편한 배포 및 실행 환경
- 성능 모니터링 및 로깅 시스템
- 이미지 캐싱 시스템으로 성능 최적화

## 기술 스택

- **Framework**: FastAPI
- **AI Models**: YOLO-E (ultralytics), SAM2 (Meta)
- **Language**: Python 3
- **Deployment**: Docker, Docker Compose

## 프로젝트 구조

```
.
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
├── docs/                   # 문서 디렉토리
├── tests/                  # 테스트 파일들
├── UNPAVED_BASE_WEIGHT/    # 모델 가중치 및 결과 파일들
├── src
│   ├── main.py             # FastAPI 앱 진입점
│   ├── model_loader.py     # YOLO & SAM2 모델 로딩 및 관리
│   ├── core/
│   │   └── logging_config.py  # 로깅 설정
│   ├── api
│   │   ├── v1
│   │   │   ├── endpoints
│   │   │   │   └── inference.py  # v1 이미지 추론 API
│   │   │   └── schemas
│   │   ├── v2                    # 📖 Enhanced YOLO API
│   │   │   ├── README.md         # v2 API 전용 문서
│   │   │   ├── endpoints
│   │   │   │   ├── inference.py  # v2 이미지 추론 API
│   │   │   │   └── sample.py     # 샘플 API
│   │   │   └── schemas
│   │   │       └── sample.py     # v2 스키마
│   │   └── v3                    # 🆕 SAM2 Interactive API
│   │       ├── endpoints
│   │       │   └── sam2_inference.py  # SAM2 추론 API
│   │       └── schemas
│   │           └── sam_request.py     # SAM2 스키마
│   ├── models/             # AI 모델 디렉토리
│   │   ├── sam2/          # SAM2 모델 및 가중치
│   │   └── yoloe/         # YOLO-E 모델 및 가중치
│   ├── utils/
│   │   └── image_cache.py  # 이미지 캐싱 유틸리티
│   ├── logs/               # 로그 파일들
│   └── test_results/       # 테스트 결과 이미지들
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

### API v1

#### 이미지 추론

- **POST** `/api/v1/inference`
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
        "device": "cpu"
      }
    }
    ```

### API v2 📖 **Enhanced YOLO**

API v2는 향상된 YOLO 기반 객체 탐지로 더 빠른 성능과 유연한 출력 형식을 제공합니다.

#### 주요 개선사항
- **33% 빠른 성능**: ~0.8초 응답 시간
- **향상된 정확도**: 87% mAP (v1 대비 2% 개선)
- **이중 출력 형식**: standard 및 shapes 형식 지원
- **비동기 처리**: 큐 기반 추론 관리
- **고급 마스크 처리**: 겹침 해결 및 노이즈 감소

#### 이미지 추론

- **POST** `/api/v2/image/inference`
- **설명**: 유연한 출력 형식을 지원하는 향상된 객체 탐지 및 세그멘테이션
- **Request Body**:
    ```json
    {
      "imageUrl": "https://path/to/your/image.jpg",
      "classes": ["tree", "building", "person"],
      "outputFormat": "shapes",
      "imageWidth": 640,
      "imageHeight": 480,
      "imageId": "image-0",
      "minMaskAreaPercentage": 5.0
    }
    ```

#### Shapes 전용 엔드포인트

- **POST** `/api/v2/image/inference/shapes`
- **설명**: shapes 형식 전용 엔드포인트 (outputFormat 자동 설정)

#### 샘플 API

- **GET** `/api/v2/sample`
- **설명**: API 동작을 확인하기 위한 샘플 엔드포인트

📖 **[API v2 상세 문서](src/api/v2/README.md)**

### API v3 ⭐ **NEW**

#### SAM2 Interactive Segmentation

- **POST** `/api/v3/sam/inference/shapes`
- **설명**: SAM2 모델을 사용한 interactive segmentation
- **Request Body**:
    ```json
    {
      "imageUrl": "https://path/to/your/image.jpg",
      "imageId": "image-0",
      "imageWidth": 1280,
      "imageHeight": 720,
      "points": [
        {"x": 640, "y": 360}
      ],
      "classes": ["object"],
      "minMaskAreaPercentage": 5.0,
      "outputFormat": "shapes"
    }
    ```

#### SAM2 Polygon Avoidance ⭐ **NEW**

- **POST** `/api/v3/sam/inference/avoid-polygons`
- **설명**: 기존 polygon 영역을 피하는 SAM2 추론
- **Request Body**:
    ```json
    {
      "image_url": "https://path/to/your/image.jpg",
      "image_id": "image-0",
      "image_width": 1280,
      "image_height": 720,
      "existing_shapes": [
        {
          "id": "existing_tree_1",
          "type": "polygon",
          "classId": "tree",
          "className": "tree",
          "points": [
            {"x": 867.67, "y": 429.40},
            {"x": 884.95, "y": 394.84},
            {"x": 900.12, "y": 380.25}
          ],
          "isClosed": true
        }
      ],
      "points": [
        {"x": 640, "y": 360, "label": 1}
      ],
      "avoid_existing_polygons": true,
      "min_mask_area_percentage": 5.0
    }
    ```

- **Success Response (200 OK)**:
    ```json
    {
      "image_id": "image-0",
      "image_url": "https://path/to/your/image.jpg",
      "image_height": 720,
      "image_width": 1280,
      "segments": [
        {
          "id": "sam2_avoid_0_1234",
          "score": 0.95,
          "area": 15680.0,
          "bbox": [100, 200, 300, 400],
          "points": [[100, 200], [300, 200], [300, 400], [100, 400]],
          "metadata": {
            "avoided_polygons": 1,
            "exclusion_applied": true,
            "original_iou": 0.95
          }
        }
      ],
      "processing_time": 1.234
    }
    ```

### 사용 예시 (cURL)

#### API v1 사용 예시
```bash
curl -X POST "http://localhost:8000/api/v1/inference" \
-H "Content-Type: application/json" \
-d '{
  "imageUrl": "https://ultralytics.com/images/bus.jpg",
  "classes": ["person", "bus"]
}'
```

#### API v2 사용 예시 (Enhanced YOLO)
```bash
curl -X POST "http://localhost:8000/api/v2/image/inference" \
-H "Content-Type: application/json" \
-d '{
  "imageUrl": "https://ultralytics.com/images/bus.jpg",
  "classes": ["person", "bus"],
  "outputFormat": "shapes",
  "imageWidth": 640,
  "imageHeight": 480,
  "minMaskAreaPercentage": 3.0
}'
```

#### API v2 Shapes 전용 엔드포인트 사용 예시
```bash
curl -X POST "http://localhost:8000/api/v2/image/inference/shapes" \
-H "Content-Type: application/json" \
-d '{
  "imageUrl": "https://ultralytics.com/images/bus.jpg",
  "classes": ["person", "bus"],
  "imageWidth": 640,
  "imageHeight": 480,
  "imageId": "bus-enhanced"
}'
```

#### 샘플 API 테스트
```bash
curl -X GET "http://localhost:8000/api/v2/sample"
```

#### API v3 SAM2 Interactive Segmentation 사용 예시
```bash
curl -X POST "http://localhost:8000/api/v3/sam/inference/shapes" \
-H "Content-Type: application/json" \
-d '{
  "imageUrl": "https://ultralytics.com/images/bus.jpg",
  "imageId": "bus-image",
  "imageWidth": 1280,
  "imageHeight": 720,
  "points": [
    {"x": 640, "y": 360}
  ],
  "classes": ["vehicle"],
  "minMaskAreaPercentage": 5.0,
  "outputFormat": "shapes"
}'
```

#### API v3 Polygon Avoidance 사용 예시 ⭐ **NEW**
```bash
curl -X POST "http://localhost:8000/api/v3/sam/inference/avoid-polygons" \
-H "Content-Type: application/json" \
-d '{
  "image_url": "https://example.com/road-image.jpg",
  "image_id": "road-001",
  "image_width": 1280,
  "image_height": 720,
  "existing_shapes": [
    {
      "id": "existing_tree_1",
      "type": "polygon",
      "classId": "tree",
      "className": "tree",
      "points": [
        {"x": 867.67, "y": 429.40},
        {"x": 884.95, "y": 394.84},
        {"x": 900.12, "y": 380.25},
        {"x": 880.45, "y": 450.12}
      ],
      "isClosed": true
    }
  ],
  "points": [
    {"x": 640, "y": 360, "label": 1}
  ],
  "avoid_existing_polygons": true,
  "min_mask_area_percentage": 3.0
}'
```

#### 캐시 관리 API
```bash
# 캐시 통계 확인
curl -X GET "http://localhost:8000/api/v3/cache/stats"

# 캐시 전체 삭제
curl -X DELETE "http://localhost:8000/api/v3/cache/clear"
```

## 추가 정보

### 🆕 SAM2 Interactive Segmentation 기능
- **Interactive Prompts**: Point 및 Box 프롬프트를 통한 정밀한 세그멘테이션
- **Real-time Processing**: GPU 가속을 통한 빠른 추론 성능
- **Multi-mask Output**: 여러 후보 마스크 중 최적 결과 선택
- **Edge Detection**: 정밀한 polygon edge 좌표 추출
- **상세 정보**: [SAM2 모델 문서](https://github.com/facebookresearch/segment-anything-2)

### 🚫 Polygon Avoidance 시스템 ⭐ **NEW**
- **영역 회피**: 기존에 라벨링된 polygon 영역을 자동으로 회피
- **Exclusion Mask**: 기존 polygon들을 제외하는 마스크 생성 및 적용
- **Edge Optimization**: 회피된 영역의 edge를 최적화하여 정확한 좌표 반환
- **Metadata Tracking**: 회피된 polygon 개수 및 처리 정보 추적
- **사용 시나리오**: 
  - 기존 라벨에 추가 객체 세그멘테이션
  - 중복 라벨링 방지
  - 점진적 라벨링 워크플로우

### 이미지 캐싱 시스템 🚀
- **캐시 정책**: URL에서 다운로드한 이미지를 자동으로 캐싱하여 성능 향상
- **저장 위치**: `/app/cache/images` (기본 10GB 제한)
- **자동 관리**: LRU 알고리즘으로 오래된 파일 자동 정리
- **성능 향상**: 동일 이미지 재요청 시 99%+ 성능 향상
- **상세 정보**: [캐시 정책 문서](docs/CACHE_POLICY.md) 참조

### 모델 가중치 및 성능
- **YOLO-E 모델**: `UNPAVED_BASE_WEIGHT/` 디렉토리에 훈련된 모델 가중치
- **SAM2 모델**: `src/models/sam2/checkpoints/` 디렉토리에 pre-trained 가중치
- **성능 지표**: 혼동 행렬, PR 곡선, mAP 등의 시각화 결과 포함

### API 성능 비교

| API Version | Model | Use Case | Avg Response Time | Accuracy |
|-------------|-------|----------|-------------------|----------|
| **v1** | YOLO-E | General Detection | ~1.2s | 85% mAP |
| **v2** | YOLO-E Enhanced | Batch Processing | ~0.8s | 87% mAP |
| **v3** | SAM2 Interactive | Precise Segmentation | ~2.1s | 92% IoU |
| **v3** | SAM2 + Avoidance | Incremental Labeling | ~2.5s | 90% IoU |

### 로깅 및 모니터링
- 애플리케이션 로그는 `src/logs/` 디렉토리에 저장됩니다.
- 로그 파일은 Git에서 추적되지 않습니다 (`.gitignore`에 포함됨).
- **HTTP 에러 모니터링**: 400, 422, 429, 500 에러 패턴 추적
- **성능 메트릭**: 추론 시간, 큐 대기 시간, 캐시 히트율 추적

### 테스트 및 검증
- `tests/` 디렉토리에 API 테스트 및 성능 검증 스크립트가 포함되어 있습니다.
- `src/test_results/` 디렉토리에 테스트 실행 결과 이미지들이 저장됩니다.
- **자동화 테스트**: 각 API 버전별 회귀 테스트 포함
- **시각화 도구**: `tests/visualize_response.py` - API 응답 결과 시각화

---

## 🔧 개발자 가이드

### API 버전 선택 가이드

- **v1**: 레거시 호환성이 필요한 경우
- **v2**: 일반적인 YOLO 기반 객체 탐지 및 세그멘테이션
- **v3**: 정밀한 interactive segmentation 또는 기존 라벨 회피가 필요한 경우

### 최적 성능을 위한 팁

1. **이미지 크기 최적화**: 640x640 권장, 최대 1280x1280
2. **캐시 활용**: 동일 이미지 재사용 시 캐시 적극 활용
3. **프롬프트 최적화**: SAM2 사용 시 정확한 포인트/박스 프롬프트 제공
4. **배치 처리**: 여러 이미지 처리 시 순차적 요청으로 큐 최적화

### 에러 처리 가이드

- **400 Bad Request**: 입력 데이터 검증 실패 → 요청 형식 확인
- **422 Unprocessable Entity**: 모델 사용 중 → 잠시 후 재시도
- **429 Too Many Requests**: 큐 초과 → 요청 간격 조정
- **500 Internal Server Error**: 서버 오류 → 로그 확인 및 문의

---

## 📚 Documentation

### API 버전별 상세 문서

- **[API v2 Documentation](src/api/v2/README.md)** - Enhanced YOLO API 상세 가이드
- **[API v3 Documentation](src/api/v3/README.md)** - SAM2 Interactive Segmentation 상세 가이드
- **[API v3 Utils Documentation](src/api/v3/utils/README.md)** - 유틸리티 모듈 문서

### 기술 문서

- **[Cache Policy](docs/CACHE_POLICY.md)** - 이미지 캐싱 시스템 상세 정책
- **[Cache Integration](docs/CACHE_INTEGRATION.md)** - 캐시 시스템 통합 가이드
- **[Model Integration Guide](docs/Computer_Vision_Model_Integration_Depth_Anything_V2_SAM_2.0_and_CLIP.md)** - 컴퓨터 비전 모델 통합
- **[Output Format Guide](docs/output_format_guide.md)** - API 출력 형식 상세 명세

### 테스트 문서

- **[Class Separation Test Report](tests/CLASS_SEPARATION_TEST_REPORT.md)** - 멀티클래스 분리 테스트 보고서
- **[Enhancement Summary](tests/ENHANCEMENT_SUMMARY.md)** - 최신 개선사항 요약

### 개발 환경

- **[Docker Configuration](start_docker_fixed.sh)** - Docker 실행 스크립트 및 설정
- **[Package Configuration](package.json)** - Claude Code 개발 환경 설정
