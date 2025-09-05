# Advanced Merge API 시각화 테스트 도구

새로운 고급 마스크 병합 기능을 테스트하고 시각화하는 종합적인 도구 모음입니다.

## 🎯 기능 개요

사용자 요청 로직에 따른 고급 마스크 병합 시스템:
- **기존 polygon과 새 inference 결과를 레이어별로 구분** (기존=1, 새로운=2)
- **겹치는 영역에서 기존 mask 좌표 우선 사용**
- **Zero-pad를 활용한 구분 가능한 polygon 추출**
- **불필요한 inference 방지로 성능 최적화**

## 📁 파일 구성

### 🚀 실행 스크립트
- **`run_advanced_merge_visualization.sh`** - 종합 테스트 실행 (권장)
- **`quick_advanced_merge_test.sh`** - 빠른 API 테스트
- **`test_advanced_merge.py`** - 포괄적 Python 테스트 및 시각화
- **`visualize_layered_masks.py`** - 레이어별 마스크 분석 도구

### 📋 테스트 시나리오
1. **기존 polygon 내부 점** - inference 스킵 확인
2. **기존 polygon 외부 점** - 새 inference 확인
3. **순수 inference** - 기존 기능 호환성
4. **혼합 케이스** - 복합 상황 처리
5. **기존 shapes 없음** - 일반 SAM2 동작

## 🛠️ 사용법

### 종합 테스트 (권장)
```bash
# 모든 테스트를 한 번에 실행
./run_advanced_merge_visualization.sh
```

### 개별 도구 사용

#### 1. 빠른 API 테스트
```bash
./quick_advanced_merge_test.sh
```

#### 2. 포괄적 Python 테스트
```bash
python3 test_advanced_merge.py \
    --image-url "http://172.16.62.53:8000/sample_images/frame_00031.png" \
    --base-url "http://172.16.62.53:8000" \
    --output-dir "my_test_results"
```

#### 3. 특정 시나리오만 테스트
```bash
python3 test_advanced_merge.py \
    --image-url "http://172.16.62.53:8000/sample_images/frame_00031.png" \
    --scenario 2  # 1-5 중 선택
```

#### 4. 레이어별 마스크 시각화
```bash
python3 visualize_layered_masks.py \
    --response-file "test_results/scenario_01_response.json" \
    --image-url "http://172.16.62.53:8000/sample_images/frame_00031.png" \
    --output-dir "layer_analysis"
```

## 📊 출력 결과

### 디렉토리 구조
```
advanced_merge_test_결과/
├── 01_quick_tests/          # 빠른 API 테스트
│   ├── test1_inside_existing.json
│   ├── test2_outside_existing.json
│   ├── test3_pure_inference.json
│   └── test4_mixed_points.json
├── 02_comprehensive_tests/  # 포괄적 테스트
│   ├── scenario_01_*.jpg    # 시각화 결과
│   ├── scenario_01_response.json
│   └── ...
├── 03_layered_visualization/ # 레이어별 분석
│   ├── scenario_01_response/
│   │   ├── layered_comparison.png
│   │   ├── individual_layers/
│   │   └── analysis.json
│   └── ...
└── 04_analysis_report/      # 종합 리포트
    └── ADVANCED_MERGE_TEST_REPORT.md
```

### 시각화 결과
- **원본 이미지와 polygon 오버레이**
- **레이어별 마스크** (0=배경, 1=기존, 2=새로운)
- **통계 분석** (픽셀 수, 백분율, 처리 시간)
- **개별 레이어 마스크**

## 🔧 요구사항

### 시스템 요구사항
- Python 3.7+
- curl, jq (Linux 도구)
- API 서버 실행 중

### Python 패키지
```bash
pip install opencv-python numpy matplotlib requests
```

### API 서버
- 베이스 URL: `http://172.16.62.53:8000` (기본값)
- 엔드포인트: `/api/v3/sam/inference/advanced-merge`

## 🧪 API 엔드포인트

### Advanced Merge API
```http
POST /api/v3/sam/inference/advanced-merge
Content-Type: application/json

{
  "imageUrl": "이미지 URL",
  "points": [[x, y], ...],
  "classes": ["클래스명"],
  "existingShapes": [
    {
      "id": "polygon1",
      "type": "polygon",
      "className": "기존객체",
      "points": [{"x": 100, "y": 100}, ...]
    }
  ],
  "minMaskAreaPercentage": 1.0
}
```

### 응답 형태
```json
{
  "imageId": "이미지ID",
  "shapes": [
    {
      "className": "객체명",
      "points": [{"x": 100, "y": 100}, ...],
      "metadata": {"source": "existing_coordinates | new_inference"}
    }
  ],
  "total_detections": 2,
  "processing_times": {
    "total_duration_ms": 150.5,
    "inference_ms": 120.0
  }
}
```

## 🔍 핵심 기능 검증

### ✅ 확인 항목
- [ ] **포인트 겹침 감지**: 기존 polygon 내 점 감지 시 inference 스킵
- [ ] **새 영역 inference**: 새로운 영역에서의 정상적인 SAM2 실행
- [ ] **레이어 구분**: 기존(값=1)과 새로운(값=2) 명확한 구분
- [ ] **좌표 우선순위**: 겹치는 영역에서 기존 좌표 재사용
- [ ] **성능 최적화**: 불필요한 연산 방지

### 📈 성능 지표
- **처리 시간**: 기존 polygon 내 점 → ~0ms (스킵)
- **메모리 효율성**: 레이어별 구분으로 최적화
- **정확도**: 기존 좌표 재사용으로 일관성 유지

## 🐛 트러블슈팅

### API 연결 오류
```bash
# API 헬스체크
curl http://172.16.62.53:8000/api/v3/sam/health

# 서버 상태 확인
curl http://172.16.62.53:8000/cache/stats
```

### Python 패키지 오류
```bash
# 필수 패키지 설치
pip install opencv-python numpy matplotlib requests

# 패키지 확인
python3 -c "import cv2, numpy, matplotlib, requests; print('모든 패키지 정상')"
```

### 권한 오류
```bash
# 실행 권한 부여
chmod +x *.sh *.py
```

## 📝 로그 및 디버깅

### 상세 로그 확인
- API 응답 JSON 파일에서 `processing_times` 확인
- 각 시나리오별 `analysis.json` 파일 참조
- 시각화 결과의 통계 정보 활용

### 문제 진단
1. **API 응답 없음**: 서버 상태 및 URL 확인
2. **빈 shapes**: 포인트 좌표 및 기존 shapes 데이터 확인
3. **시각화 오류**: 이미지 URL 및 Python 패키지 확인

---

## 💡 사용자 요청 로직 구현 확인

이 도구들을 통해 다음 로직이 올바르게 구현되었는지 확인할 수 있습니다:

1. **Input point가 기존 mask와 겹치는지 확인**
   - 겹칠 경우: inference 제외
   - 겹치지 않을 경우: inference 진행

2. **Inference 결과와 기존 polygon 병합**
   - 새로운 inference된 mask 위에 기존 mask polygon 결과를 겹침
   - 새롭게 inference된 mask 영역의 일부를 가림

3. **레이어별 polygon 추출**
   - 기존 mask=1, 새 inference=2로 구분
   - Zero-pad에서 각각의 polygon을 구분하여 추출

4. **겹치는 부분에서 기존 mask 좌표 우선 사용**
   - 기존 polygon edge 좌표 활용
   - 일관성 있는 결과 보장

**테스트를 통해 이 모든 로직이 정확히 구현되었는지 확인하세요!** 🎯
