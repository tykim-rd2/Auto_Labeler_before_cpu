#!/bin/bash
"""
Advanced Merge API 빠른 테스트 스크립트
새로운 고급 마스크 병합 기능을 빠르게 테스트합니다.
"""

# 기본 설정
BASE_URL="http://172.16.62.23:8000"
API_ENDPOINT="/api/v3/sam/inference/"
IMAGE_URL="http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
OUTPUT_DIR="advanced_merge_quick_test"

echo "=== Advanced Merge API 빠른 테스트 ==="
echo "API URL: ${BASE_URL}${API_ENDPOINT}"
echo "이미지 URL: ${IMAGE_URL}"
echo "출력 디렉토리: ${OUTPUT_DIR}"
echo ""

# 출력 디렉토리 생성
mkdir -p "${OUTPUT_DIR}"

# 테스트 케이스 1: 기존 polygon 내부 점 (inference 스킵 예상)
echo "테스트 1: 기존 polygon 내부 점 (inference 스킵)"
curl -X POST "${BASE_URL}${API_ENDPOINT}" \
  -H "Content-Type: application/json" \
  -d '{
    "imageUrl": "'${IMAGE_URL}'",
    "points": [[150, 150]],
    "classes": ["test_object"],
    "existingShapes": [
      {
        "id": "existing_1",
        "type": "polygon", 
        "classId": "tree",
        "className": "tree",
        "points": [
          {"x": 100, "y": 100},
          {"x": 200, "y": 100},
          {"x": 200, "y": 200},
          {"x": 100, "y": 200}
        ]
      }
    ],
    "minMaskAreaPercentage": 1.0
  }' | jq '.' > "${OUTPUT_DIR}/test1_inside_existing.json"

echo "✅ 테스트 1 완료: ${OUTPUT_DIR}/test1_inside_existing.json"
echo ""

# 테스트 케이스 2: 기존 polygon 외부 점 (새 inference 예상)
echo "테스트 2: 기존 polygon 외부 점 (새 inference)"
curl -X POST "${BASE_URL}${API_ENDPOINT}" \
  -H "Content-Type: application/json" \
  -d '{
    "imageUrl": "'${IMAGE_URL}'",
    "points": [[500, 400]],
    "classes": ["new_object"],
    "existingShapes": [
      {
        "id": "existing_1",
        "type": "polygon",
        "classId": "building", 
        "className": "building",
        "points": [
          {"x": 100, "y": 100},
          {"x": 200, "y": 100},
          {"x": 200, "y": 200},
          {"x": 100, "y": 200}
        ]
      }
    ],
    "minMaskAreaPercentage": 1.0
  }' | jq '.' > "${OUTPUT_DIR}/test2_outside_existing.json"

echo "✅ 테스트 2 완료: ${OUTPUT_DIR}/test2_outside_existing.json"
echo ""

# 테스트 케이스 3: 기존 shapes 없이 순수 inference
echo "테스트 3: 기존 shapes 없이 순수 inference"
curl -X POST "${BASE_URL}${API_ENDPOINT}" \
  -H "Content-Type: application/json" \
  -d '{
    "imageUrl": "'${IMAGE_URL}'",
    "points": [[300, 300]],
    "classes": ["pure_new"],
    "existingShapes": [],
    "minMaskAreaPercentage": 1.0
  }' | jq '.' > "${OUTPUT_DIR}/test3_pure_inference.json"

echo "✅ 테스트 3 완료: ${OUTPUT_DIR}/test3_pure_inference.json"
echo ""

# 테스트 케이스 4: 여러 점 (혼합 케이스)
echo "테스트 4: 여러 점 (일부는 기존 내부, 일부는 외부)"
curl -X POST "${BASE_URL}${API_ENDPOINT}" \
  -H "Content-Type: application/json" \
  -d '{
    "imageUrl": "'${IMAGE_URL}'",
    "points": [[150, 150], [500, 400]],
    "classes": ["mixed_object"],
    "existingShapes": [
      {
        "id": "existing_1",
        "type": "polygon",
        "classId": "mixed_area",
        "className": "mixed_area", 
        "points": [
          {"x": 100, "y": 100},
          {"x": 200, "y": 100}, 
          {"x": 200, "y": 200},
          {"x": 100, "y": 200}
        ]
      }
    ],
    "minMaskAreaPercentage": 1.0
  }' | jq '.' > "${OUTPUT_DIR}/test4_mixed_points.json"

echo "✅ 테스트 4 완료: ${OUTPUT_DIR}/test4_mixed_points.json"
echo ""

# 결과 요약
echo "=== 테스트 결과 요약 ==="
echo "모든 테스트 결과가 ${OUTPUT_DIR}/ 디렉토리에 저장되었습니다."
echo ""
echo "각 테스트 결과 확인:"
echo "1. 기존 polygon 내부 점: ${OUTPUT_DIR}/test1_inside_existing.json"
echo "2. 기존 polygon 외부 점: ${OUTPUT_DIR}/test2_outside_existing.json" 
echo "3. 순수 inference: ${OUTPUT_DIR}/test3_pure_inference.json"
echo "4. 혼합 케이스: ${OUTPUT_DIR}/test4_mixed_points.json"
echo ""

# 간단한 응답 분석
echo "=== 응답 요약 ==="
for test_file in "${OUTPUT_DIR}"/*.json; do
    if [ -f "$test_file" ]; then
        echo "파일: $(basename "$test_file")"
        shapes_count=$(jq '.shapes | length' "$test_file" 2>/dev/null || echo "N/A")
        total_detections=$(jq '.total_detections' "$test_file" 2>/dev/null || echo "N/A")
        processing_time=$(jq '.processing_times.total_duration_ms' "$test_file" 2>/dev/null || echo "N/A")
        
        echo "  - Shapes: ${shapes_count}개"
        echo "  - Total Detections: ${total_detections}"
        echo "  - Processing Time: ${processing_time}ms"
        echo ""
    fi
done

echo "Python 시각화 스크립트로 결과 시각화:"
echo "python3 test_advanced_merge.py --image-url '${IMAGE_URL}' --output-dir '${OUTPUT_DIR}_visualization'"
echo ""
echo "=== 테스트 완료 ==="
