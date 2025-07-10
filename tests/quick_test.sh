#!/bin/bash

# 빠른 테스트 스크립트 - 서버 환경용 (GUI 없음)
echo "=== API 응답 시각화 빠른 테스트 (서버 환경) ==="

# 1. 기존 응답 파일로 시각화 테스트
echo "1. 기존 응답 파일 시각화 테스트..."
if [ -f "../data/0710_apt_sample_response_v2.json" ]; then
    python3 visualize_response.py --response-file ../data/0710_apt_sample_response_v2.json --save --output quick_test_result.jpg
    echo "✅ 시각화 완료: quick_test_result.jpg"
else
    echo "❌ 샘플 응답 파일을 찾을 수 없습니다: ../data/0710_apt_sample_response_v2.json"
fi

echo ""

# 2. API 테스트 및 시각화 (저장만)
echo "2. API 테스트 및 시각화 테스트..."
python3 test_and_visualize.py --save-response --save-visualization --output-dir quick_test_results
echo "✅ API 테스트 완료: quick_test_results/ 디렉토리 확인"

echo ""

# 3. 결과 파일 확인
echo "3. 생성된 파일 확인..."
if [ -d "quick_test_results" ]; then
    echo "📁 quick_test_results/ 디렉토리:"
    ls -la quick_test_results/
fi

if [ -f "quick_test_result.jpg" ]; then
    echo "📄 quick_test_result.jpg 생성됨"
    # 파일 크기 확인
    file_size=$(du -h quick_test_result.jpg | cut -f1)
    echo "   파일 크기: $file_size"
fi

echo ""
echo "=== 테스트 완료 ==="
echo "💡 서버 환경에서는 GUI 표시가 비활성화되어 있습니다."
echo "💡 결과를 확인하려면 생성된 .jpg 파일을 다운로드하여 확인하세요."
echo "💡 파일 전송 예시: scp user@server:path/to/quick_test_result.jpg ." 