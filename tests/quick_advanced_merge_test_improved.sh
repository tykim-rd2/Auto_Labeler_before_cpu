#!/bin/bash
"""
Advanced Merge API 테스트 스크립트 (개선된 버전)
결과 보고서 및 시각화 포함
"""

# 색상 코드 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 기본 설정
BASE_URL="http://172.16.62.23:8000"
API_ENDPOINT="/api/v3/sam/inference/"
IMAGE_URL="http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
OUTPUT_DIR="advanced_merge_quick_test"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${OUTPUT_DIR}/test_log_${TIMESTAMP}.txt"

# 함수: 로그 출력
log() {
    echo -e "$1" | tee -a "$LOG_FILE"
}

# 함수: API 호출 및 결과 저장
call_api() {
    local test_name=$1
    local request_body=$2
    local output_file=$3
    
    log "${BLUE}🔄 Executing: ${test_name}${NC}"
    
    # API 호출 시작 시간
    start_time=$(date +%s%N)
    
    # API 호출
    response=$(curl -s -X POST "${BASE_URL}${API_ENDPOINT}" \
        -H "Content-Type: application/json" \
        -d "${request_body}")
    
    # API 호출 종료 시간
    end_time=$(date +%s%N)
    elapsed_time=$(( ($end_time - $start_time) / 1000000 ))
    
    # 응답 저장
    echo "$response" | jq '.' > "$output_file" 2>/dev/null
    
    # 결과 확인
    if [ $? -eq 0 ]; then
        success=$(echo "$response" | jq -r '.success' 2>/dev/null)
        if [ "$success" = "true" ]; then
            log "${GREEN}✅ ${test_name} - SUCCESS (${elapsed_time}ms)${NC}"
            return 0
        else
            error=$(echo "$response" | jq -r '.error' 2>/dev/null)
            log "${YELLOW}⚠️  ${test_name} - WARNING: ${error} (${elapsed_time}ms)${NC}"
            return 1
        fi
    else
        log "${RED}❌ ${test_name} - FAILED (${elapsed_time}ms)${NC}"
        echo "$response" > "$output_file"
        return 2
    fi
}

# 메인 실행
echo "======================================================================"
echo "      ADVANCED MERGE API TEST SUITE - IMPROVED VERSION"
echo "======================================================================"
echo "Timestamp: $(date)"
echo "API URL: ${BASE_URL}${API_ENDPOINT}"
echo "Output Directory: ${OUTPUT_DIR}"
echo "======================================================================"
echo ""

# 출력 디렉토리 생성
mkdir -p "${OUTPUT_DIR}"

# 로그 파일 초기화
echo "Test Execution Log - $(date)" > "$LOG_FILE"
echo "=====================================================================" >> "$LOG_FILE"

# 테스트 카운터
total_tests=0
passed_tests=0
failed_tests=0

# 테스트 케이스 1: 기존 polygon 내부 점
((total_tests++))
call_api "Test 1: Inside Existing Polygon" \
'{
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
}' "${OUTPUT_DIR}/test1_inside_existing.json"
[ $? -eq 0 ] && ((passed_tests++)) || ((failed_tests++))

# 테스트 케이스 2: 기존 polygon 외부 점
((total_tests++))
call_api "Test 2: Outside Existing Polygon" \
'{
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
}' "${OUTPUT_DIR}/test2_outside_existing.json"
[ $? -eq 0 ] && ((passed_tests++)) || ((failed_tests++))

# 테스트 케이스 3: 순수 inference (기존 shapes 없음)
((total_tests++))
call_api "Test 3: Pure Inference (No Existing Shapes)" \
'{
    "imageUrl": "'${IMAGE_URL}'",
    "points": [[300, 300]],
    "classes": ["pure_new"],
    "existingShapes": [],
    "minMaskAreaPercentage": 1.0
}' "${OUTPUT_DIR}/test3_pure_inference.json"
[ $? -eq 0 ] && ((passed_tests++)) || ((failed_tests++))

# 테스트 케이스 4: 혼합 케이스 (여러 점)
((total_tests++))
call_api "Test 4: Mixed Points Case" \
'{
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
}' "${OUTPUT_DIR}/test4_mixed_points.json"
[ $? -eq 0 ] && ((passed_tests++)) || ((failed_tests++))

# 테스트 케이스 5: 경계 공유 테스트
((total_tests++))
call_api "Test 5: Boundary Sharing Test" \
'{
    "imageUrl": "'${IMAGE_URL}'",
    "points": [[250, 150]],
    "classes": ["boundary_object"],
    "existingShapes": [
      {
        "id": "existing_1",
        "type": "polygon",
        "classId": "adjacent_area",
        "className": "adjacent_area", 
        "points": [
          {"x": 100, "y": 100},
          {"x": 200, "y": 100}, 
          {"x": 200, "y": 200},
          {"x": 100, "y": 200}
        ]
      }
    ],
    "minMaskAreaPercentage": 1.0
}' "${OUTPUT_DIR}/test5_boundary_sharing.json"
[ $? -eq 0 ] && ((passed_tests++)) || ((failed_tests++))

echo ""
log "======================================================================"
log "                         TEST EXECUTION SUMMARY"
log "======================================================================"
log "Total Tests: ${total_tests}"
log "${GREEN}Passed: ${passed_tests}${NC}"
log "${RED}Failed: ${failed_tests}${NC}"
log "Success Rate: $(( passed_tests * 100 / total_tests ))%"
log "======================================================================"

# 결과 분석 및 보고서 생성
echo ""
log "${BLUE}📊 Analyzing test results...${NC}"

# Quick analysis using jq
echo ""
echo "Quick Analysis:"
echo "---------------"
for test_file in "${OUTPUT_DIR}"/*.json; do
    if [ -f "$test_file" ]; then
        filename=$(basename "$test_file")
        shapes_count=$(jq '.shapes | length' "$test_file" 2>/dev/null || echo "0")
        total_detections=$(jq '.total_detections' "$test_file" 2>/dev/null || echo "N/A")
        processing_time=$(jq '.processing_times.total_duration_ms' "$test_file" 2>/dev/null || echo "N/A")
        success=$(jq -r '.success' "$test_file" 2>/dev/null || echo "false")
        
        if [ "$success" = "true" ]; then
            status_icon="✅"
        else
            status_icon="❌"
        fi
        
        printf "%s %-35s | Shapes: %3s | Time: %8s ms\n" \
            "$status_icon" "$filename" "$shapes_count" "$processing_time"
    fi
done

# Python 보고서 생성
echo ""
log "${BLUE}📝 Generating comprehensive report and visualization...${NC}"

if command -v python3 &> /dev/null; then
    python3 test_results_reporter.py \
        --output-dir "${OUTPUT_DIR}" \
        --image-url "${IMAGE_URL}"
    
    if [ $? -eq 0 ]; then
        log "${GREEN}✅ Report generated successfully!${NC}"
        log "   📁 Reports available in: ${OUTPUT_DIR}_reports/"
        
        # Open HTML report if possible
        if command -v xdg-open &> /dev/null; then
            xdg-open "${OUTPUT_DIR}_reports/test_report.html" 2>/dev/null &
        elif command -v open &> /dev/null; then
            open "${OUTPUT_DIR}_reports/test_report.html" 2>/dev/null &
        fi
    else
        log "${YELLOW}⚠️  Report generation encountered issues${NC}"
    fi
else
    log "${YELLOW}⚠️  Python3 not found. Skipping detailed report generation.${NC}"
fi

echo ""
log "======================================================================"
log "                        TEST SUITE COMPLETED"
log "======================================================================"
log "Results saved in: ${OUTPUT_DIR}/"
log "Log file: ${LOG_FILE}"
log "Timestamp: $(date)"
log "======================================================================"