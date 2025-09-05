#!/usr/bin/env python3
"""
Advanced Merge API 데모 스크립트
사용자 요청 로직의 핵심 기능을 간단히 시연합니다.
"""

import requests
import json
import cv2
import numpy as np
from typing import Dict, Any

# 데모 설정
BASE_URL = "http://172.16.62.23:8000"
IMAGE_URL = "http://172.16.62.23:8000/sample_images/frame_00031.png"

# 테스트용 기존 polygon (샘플)
EXISTING_SHAPES = [
    {
        "id": "demo_existing_1",
        "type": "polygon",
        "classId": "tree",
        "className": "tree",
        "points": [
            {"x": 150, "y": 150},
            {"x": 250, "y": 150},
            {"x": 250, "y": 250},
            {"x": 150, "y": 250}
        ]
    }
]

def demo_scenario_1():
    """시나리오 1: 기존 polygon 내부 점 - inference 스킵 예상"""
    print("\n🎯 시나리오 1: 기존 polygon 내부 점 (inference 스킵)")
    print("-" * 50)
    
    request_data = {
        "imageUrl": IMAGE_URL,
        "points": [[200, 200]],  # 기존 polygon 내부
        "classes": ["test_object"],
        "existingShapes": EXISTING_SHAPES,
        "minMaskAreaPercentage": 1.0
    }
    
    response = call_advanced_merge_api(request_data)
    analyze_response(response, "기존 polygon만 반환되어야 함")

def demo_scenario_2():
    """시나리오 2: 기존 polygon 외부 점 - 새 inference 예상"""
    print("\n🎯 시나리오 2: 기존 polygon 외부 점 (새 inference)")
    print("-" * 50)
    
    request_data = {
        "imageUrl": IMAGE_URL,
        "points": [[400, 400]],  # 기존 polygon 외부
        "classes": ["new_object"],
        "existingShapes": EXISTING_SHAPES,
        "minMaskAreaPercentage": 1.0
    }
    
    response = call_advanced_merge_api(request_data)
    analyze_response(response, "기존 + 새로운 polygon 반환되어야 함")

def demo_scenario_3():
    """시나리오 3: 레이어별 구분 확인"""
    print("\n🎯 시나리오 3: 레이어별 구분 (기존=1, 새로운=2)")
    print("-" * 50)
    
    # 복수의 기존 shapes
    multiple_shapes = EXISTING_SHAPES + [
        {
            "id": "demo_existing_2",
            "type": "polygon",
            "classId": "building",
            "className": "building",
            "points": [
                {"x": 300, "y": 100},
                {"x": 400, "y": 100},
                {"x": 400, "y": 200},
                {"x": 300, "y": 200}
            ]
        }
    ]
    
    request_data = {
        "imageUrl": IMAGE_URL,
        "points": [[500, 300]],  # 모든 기존 polygon 외부
        "classes": ["layered_object"],
        "existingShapes": multiple_shapes,
        "minMaskAreaPercentage": 1.0
    }
    
    response = call_advanced_merge_api(request_data)
    analyze_response(response, "다중 레이어 구분 확인")

def call_advanced_merge_api(request_data: Dict[str, Any]) -> Dict[str, Any]:
    """Advanced Merge API 호출"""
    url = f"{BASE_URL}/api/v3/sam/inference/advanced-merge"
    
    try:
        print(f"📡 API 호출: {url}")
        print(f"📝 요청 포인트: {request_data['points']}")
        print(f"📝 기존 shapes: {len(request_data.get('existingShapes', []))}개")
        
        response = requests.post(
            url,
            json=request_data,
            headers={'Content-Type': 'application/json'},
            timeout=30
        )
        response.raise_for_status()
        
        result = response.json()
        print(f"✅ API 응답 성공")
        return result
        
    except requests.exceptions.RequestException as e:
        print(f"❌ API 호출 실패: {e}")
        return {}

def analyze_response(response: Dict[str, Any], expected: str):
    """응답 분석 및 출력"""
    if not response:
        print("❌ 응답 없음")
        return
    
    shapes = response.get('shapes', [])
    total_detections = response.get('total_detections', 0)
    processing_times = response.get('processing_times', {})
    
    print(f"\n📊 응답 분석:")
    print(f"  🔸 총 shapes: {len(shapes)}개")
    print(f"  🔸 총 감지: {total_detections}개")
    print(f"  🔸 처리시간: {processing_times.get('total_duration_ms', 0):.1f}ms")
    print(f"  🔸 inference 시간: {processing_times.get('inference_ms', 0):.1f}ms")
    
    # Shape별 상세 분석
    existing_count = 0
    new_count = 0
    
    for i, shape in enumerate(shapes):
        class_name = shape.get('className', 'unknown')
        shape_id = shape.get('id', f'shape_{i}')
        points_count = len(shape.get('points', []))
        
        # 기존인지 새로운지 추정
        is_existing = ('tree' in class_name.lower() or 
                      'building' in class_name.lower() or
                      'demo_existing' in shape_id)
        
        if is_existing:
            existing_count += 1
            source = "기존"
        else:
            new_count += 1
            source = "새로운"
        
        print(f"    📍 Shape {i+1}: {class_name} ({source}, {points_count}개 점)")
    
    print(f"  🟢 기존 polygon: {existing_count}개")
    print(f"  🔴 새 inference: {new_count}개")
    
    # 예상 결과와 비교
    print(f"\n💡 예상 결과: {expected}")
    
    # 성능 지표
    inference_time = processing_times.get('inference_ms', 0)
    if inference_time == 0:
        print(f"⚡ 성능 최적화: inference 스킵됨 (0ms)")
    else:
        print(f"🔄 일반 처리: inference 수행됨 ({inference_time:.1f}ms)")

def create_visualization_mock(response: Dict[str, Any]):
    """간단한 시각화 목업 생성"""
    print(f"\n🎨 시각화 (개념적):")
    print(f"  📐 레이어별 마스크:")
    print(f"    ▫️ 배경 (값=0): 나머지 영역")
    print(f"    🟢 기존 polygon (값=1): 원본 좌표 사용")
    print(f"    🔴 새 inference (값=2): SAM2 결과")
    print(f"    🟡 겹침 영역: 기존 좌표 우선")

def main():
    """메인 데모 실행"""
    print("🚀 Advanced Merge API 데모 시작")
    print("=" * 60)
    print(f"📍 API 서버: {BASE_URL}")
    print(f"🖼️ 테스트 이미지: {IMAGE_URL}")
    print("=" * 60)
    
    # API 헬스체크
    try:
        health_response = requests.get(f"{BASE_URL}/api/v3/sam/health", timeout=10)
        if health_response.status_code == 200:
            print("✅ API 서버 정상 작동")
        else:
            print("⚠️ API 서버 상태 확인 필요")
    except:
        print("❌ API 서버에 연결할 수 없습니다")
        return
    
    # 데모 시나리오 실행
    demo_scenario_1()
    demo_scenario_2()
    demo_scenario_3()
    
    print("\n" + "=" * 60)
    print("🎉 데모 완료!")
    print("=" * 60)
    print("📝 핵심 확인 사항:")
    print("  1. 기존 polygon 내 점 → inference 스킵 (0ms)")
    print("  2. 외부 점 → 새 inference 수행")
    print("  3. 레이어별 구분 → 기존(1) + 새로운(2)")
    print("  4. 겹침 영역 → 기존 좌표 우선 사용")
    print("")
    print("🛠️ 전체 테스트는 다음 명령어로 실행:")
    print("  ./run_advanced_merge_visualization.sh")

if __name__ == "__main__":
    main()
