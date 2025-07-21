#!/usr/bin/env python3
"""
이미지 캐시 시스템 테스트 스크립트

SAM2 inference 엔드포인트에서 캐시 성능을 테스트합니다.
"""

import requests
import time
import json

# API 설정
BASE_URL = "http://localhost:8000"
SAM2_ENDPOINT = f"{BASE_URL}/api/v3/sam/inference/shapes"
CACHE_STATS_ENDPOINT = f"{BASE_URL}/api/v3/cache/stats"

# 테스트 이미지 URL
TEST_IMAGE_URL = "https://ultralytics.com/images/bus.jpg"

def test_cache_performance():
    """캐시 성능 테스트"""
    print("🚀 SAM2 이미지 캐시 성능 테스트 시작\n")
    
    # 테스트 요청 데이터
    request_data = {
        "imageUrl": TEST_IMAGE_URL,
        "points": [{"x": 320, "y": 240}],
        "classes": ["vehicle"],
        "minMaskAreaPercentage": 5.0,
        "outputFormat": "shapes"
    }
    
    # 첫 번째 요청 (캐시 미스 예상)
    print("📥 첫 번째 요청 (다운로드 예상)...")
    start_time = time.time()
    
    response1 = requests.post(SAM2_ENDPOINT, json=request_data)
    
    first_duration = time.time() - start_time
    print(f"   ⏱️  소요 시간: {first_duration:.3f}초")
    print(f"   📊 상태 코드: {response1.status_code}")
    
    if response1.status_code == 200:
        result1 = response1.json()
        print(f"   🎯 탐지된 객체 수: {result1.get('total_detections', 0)}")
        if 'processing_times' in result1:
            print(f"   ⚡ 처리 시간: {result1['processing_times']['total_duration_ms']:.1f}ms")
    
    # 캐시 통계 확인
    cache_stats1 = requests.get(CACHE_STATS_ENDPOINT).json()
    print(f"   📈 캐시 통계: 히트 {cache_stats1['hits']}, 미스 {cache_stats1['misses']}")
    
    print("\n" + "="*50 + "\n")
    
    # 두 번째 요청 (캐시 히트 예상)
    print("📥 두 번째 요청 (캐시 히트 예상)...")
    start_time = time.time()
    
    response2 = requests.post(SAM2_ENDPOINT, json=request_data)
    
    second_duration = time.time() - start_time
    print(f"   ⏱️  소요 시간: {second_duration:.3f}초")
    print(f"   📊 상태 코드: {response2.status_code}")
    
    if response2.status_code == 200:
        result2 = response2.json()
        print(f"   🎯 탐지된 객체 수: {result2.get('total_detections', 0)}")
        if 'processing_times' in result2:
            print(f"   ⚡ 처리 시간: {result2['processing_times']['total_duration_ms']:.1f}ms")
    
    # 캐시 통계 확인
    cache_stats2 = requests.get(CACHE_STATS_ENDPOINT).json()
    print(f"   📈 캐시 통계: 히트 {cache_stats2['hits']}, 미스 {cache_stats2['misses']}")
    
    # 성능 개선 계산
    if first_duration > 0 and second_duration > 0:
        improvement = ((first_duration - second_duration) / first_duration) * 100
        speedup = first_duration / second_duration
        
        print(f"\n🚀 성능 개선 결과:")
        print(f"   📈 성능 향상: {improvement:.1f}%")
        print(f"   ⚡ 속도 향상: {speedup:.1f}배 빨라짐")
        print(f"   💾 캐시 히트율: {cache_stats2['hit_rate_percent']}%")
        print(f"   📦 캐시 크기: {cache_stats2['cache_size_mb']}MB")
        print(f"   📁 캐시된 파일 수: {cache_stats2['cached_files']}개")

def test_multiple_requests():
    """다중 요청 테스트"""
    print("\n" + "="*50)
    print("🔄 다중 요청 테스트 (5회)")
    
    request_data = {
        "imageUrl": TEST_IMAGE_URL,
        "points": [{"x": 320, "y": 240}],
        "classes": ["vehicle"],
        "minMaskAreaPercentage": 5.0,
        "outputFormat": "shapes"
    }
    
    total_time = 0
    for i in range(5):
        start_time = time.time()
        response = requests.post(SAM2_ENDPOINT, json=request_data)
        duration = time.time() - start_time
        total_time += duration
        
        print(f"   요청 {i+1}: {duration:.3f}초 (상태: {response.status_code})")
    
    print(f"\n📊 평균 응답 시간: {total_time/5:.3f}초")
    
    # 최종 캐시 통계
    final_stats = requests.get(CACHE_STATS_ENDPOINT).json()
    print(f"📈 최종 캐시 통계: {json.dumps(final_stats, indent=2)}")

if __name__ == "__main__":
    try:
        test_cache_performance()
        test_multiple_requests()
        print("\n✅ 캐시 테스트 완료!")
        
    except requests.exceptions.ConnectionError:
        print("❌ API 서버에 연결할 수 없습니다. 서버가 실행 중인지 확인해주세요.")
        print("   docker-compose up -d로 서버를 시작하세요.")
        
    except Exception as e:
        print(f"❌ 테스트 중 오류 발생: {e}")