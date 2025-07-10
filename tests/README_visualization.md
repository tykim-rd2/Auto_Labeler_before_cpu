# API 응답 시각화 도구 (서버 환경용)

이 도구는 API 응답 JSON에서 이미지를 다운로드하고 shapes 데이터를 기반으로 polygon을 그려서 결과를 시각화합니다. **GUI 없는 서버 환경에서도 작동합니다.**

## 기능

- API 응답 JSON에서 이미지 URL을 통해 이미지 다운로드
- shapes 데이터의 polygon을 cv2.fillPoly로 시각화
- OpenCV를 사용한 원본/결과 비교 시각화 (GUI 없이 파일 저장)
- 클래스별 색상 구분 (tree: 녹색, unpaved: 빨간색, other: 파란색)
- 결과 이미지 저장 기능
- 서버 환경에 최적화 (X11 디스플레이 불필요)

## 설치 요구사항

```bash
pip install opencv-python-headless numpy requests
```

**참고**: 서버 환경에서는 `opencv-python-headless`를 사용하는 것을 권장합니다.

## 사용법

### 1. 기존 응답 JSON 파일 시각화

```bash
# 기본 샘플 파일 사용
python3 visualize_response.py

# 특정 파일 지정
python3 visualize_response.py --response-file data/0710_apt_sample_response_v2.json

# JSON 문자열 직접 입력
python3 visualize_response.py --response-json '{"imageUrl": "...", "shapes": [...]}'

# 결과 저장
python3 visualize_response.py --save --output my_result.jpg
```

### 2. API 테스트 및 응답 시각화

```bash
# 기본 샘플 요청으로 테스트
python3 test_and_visualize.py

# 특정 API 서버 사용
python3 test_and_visualize.py --base-url http://localhost:8000

# 요청 파일 사용
python3 test_and_visualize.py --request-file my_request.json

# 응답과 시각화 결과 모두 저장
python3 test_and_visualize.py --save-response --save-visualization

# 결과를 특정 디렉토리에 저장
python3 test_and_visualize.py --save-response --save-visualization --output-dir my_results
```

### 3. Shell 스크립트와 연동

```bash
# 1. API 요청 실행
./image_test.sh > response.json

# 2. 응답 시각화
python3 visualize_response.py --response-file response.json --save
```

### 4. 빠른 테스트

```bash
# 모든 테스트를 한 번에 실행
./quick_test.sh
```

## 파일 구조

```
tests/
├── visualize_response.py      # 응답 시각화 도구 (서버 환경용)
├── test_and_visualize.py     # API 테스트 및 시각화 통합 도구
├── image_test.sh             # 기존 API 테스트 스크립트
├── quick_test.sh             # 빠른 테스트 스크립트 (서버 환경용)
├── README_visualization.md   # 이 파일
└── test_results/             # 결과 저장 디렉토리 (자동 생성)
    ├── api_response.json     # API 응답 저장
    ├── visualization_result.jpg  # 비교 이미지 저장
    └── visualization_result_result_only.jpg  # 결과만 저장
```

## 응답 JSON 형식

시각화 도구는 다음과 같은 형식의 JSON을 처리합니다:

```json
{
  "imageId": "image-0",
  "imageUrl": "https://example.com/image.jpg",
  "shapes": [
    {
      "id": "shape-1",
      "type": "polygon",
      "classId": "tree",
      "className": "tree",
      "points": [
        {"x": 100, "y": 100, "isHighlighted": false, "isSelected": false},
        {"x": 200, "y": 100, "isHighlighted": false, "isSelected": false},
        {"x": 200, "y": 200, "isHighlighted": false, "isSelected": false},
        {"x": 100, "y": 200, "isHighlighted": false, "isSelected": false}
      ],
      "isClosed": true
    }
  ],
  "imageWidth": 640,
  "imageHeight": 480,
  "processing_times": {
    "total_duration_ms": 1000.0
  },
  "total_detections": 1
}
```

## 색상 매핑

- `tree`: 녹색 (0, 255, 0)
- `unpaved`: 빨간색 (255, 0, 0)
- `other`: 파란색 (0, 0, 255)
- 기타 클래스: 노란색 (255, 255, 0)

## 예제 실행

### 1. 기존 응답 파일로 테스트

```bash
cd tests
python3 visualize_response.py --response-file ../data/0710_apt_sample_response_v2.json --save
```

### 2. API 테스트 및 시각화

```bash
cd tests
python3 test_and_visualize.py --save-response --save-visualization
```

### 3. Shell 스크립트와 연동

```bash
cd tests
# API 요청 실행
./image_test.sh > response.json

# 응답 시각화
python3 visualize_response.py --response-file response.json --save --output test_result.jpg
```

### 4. 빠른 테스트

```bash
cd tests
./quick_test.sh
```

## 서버 환경 특화 기능

### GUI 없이 작동
- X11 디스플레이가 필요하지 않습니다
- 모든 시각화 결과는 파일로 저장됩니다
- `cv2.imshow()` 대신 `cv2.imwrite()` 사용

### 파일 전송
생성된 이미지 파일을 로컬로 다운로드하여 확인:

```bash
# 서버에서 로컬로 파일 전송
scp user@server:/path/to/visualization_result.jpg ./

# 또는 rsync 사용
rsync -avz user@server:/path/to/test_results/ ./local_results/
```

## 문제 해결

### 이미지 다운로드 실패
- URL이 유효한지 확인
- 네트워크 연결 상태 확인
- URL에 인증이 필요한 경우 적절한 헤더 추가

### OpenCV 설치 문제
```bash
# 서버 환경용 OpenCV 설치
pip install opencv-python-headless

# 또는 기존 설치 제거 후 재설치
pip uninstall opencv-python
pip install opencv-python-headless
```

### API 연결 실패
- 서버 URL 확인
- 서버가 실행 중인지 확인
- 방화벽 설정 확인

### 파일 권한 문제
```bash
# 실행 권한 부여
chmod +x visualize_response.py test_and_visualize.py quick_test.sh

# 디렉토리 생성 권한 확인
mkdir -p test_results
```

### 메모리 부족
- 큰 이미지의 경우 메모리 사용량이 높을 수 있습니다
- 이미지 크기를 줄이거나 서버 리소스를 확인하세요

## 성능 최적화

### 서버 환경에서의 팁
1. **Headless OpenCV 사용**: `opencv-python-headless` 설치
2. **배치 처리**: 여러 이미지를 한 번에 처리할 때는 메모리 관리에 주의
3. **파일 I/O 최소화**: 불필요한 파일 저장을 피하고 필요한 경우만 저장
4. **네트워크 타임아웃**: 이미지 다운로드 시 적절한 타임아웃 설정 