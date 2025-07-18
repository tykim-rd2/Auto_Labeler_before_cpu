#!/usr/bin/env python3
import sys
import os
sys.path.append('/home/tykim/workspace/project/Auto_Labeler/src')

import asyncio
import numpy as np
from PIL import Image
import tempfile
import logging

# 로깅 설정
logging.basicConfig(level=logging.INFO)

async def test_sam_fixed():
    """개선된 SAM inference 함수 직접 테스트"""
    
    print("=== SAM Inference Fixed 테스트 ===\n")
    
    try:
        # 모듈 import 테스트
        from src.api.v3.schemas.sam_request import SAMRequest, Point
        from src.api.v3.endpoints.sam_inference import sam_inference
        print("✓ 모듈 import 성공")
        
        # 테스트 이미지 생성 및 임시 저장
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        pil_image = Image.fromarray(test_image)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp_file:
            pil_image.save(tmp_file.name)
            image_path = tmp_file.name
        
        print(f"✓ 테스트 이미지 생성: {image_path}")
        
        # SAM 요청 생성 (file:// URL 사용)
        sam_request = SAMRequest(
            image_url=f"file://{image_path}",
            image_id="test_fixed_sam",
            points=[Point(x=320, y=240, label=1)],  # 중앙점
            min_mask_area_percentage=1.0
        )
        
        print("✓ SAM 요청 생성 완료")
        print(f"  - 이미지 URL: {sam_request.image_url}")
        print(f"  - 포인트: ({sam_request.points[0].x}, {sam_request.points[0].y})")
        
        print("\n--- SAM 추론 실행 ---")
        
        # SAM 추론 실행
        response = await sam_inference(sam_request)
        
        print("✅ SAM 추론 성공!")
        print(f"  - 처리 시간: {response.processing_time:.3f}초")
        print(f"  - 이미지 크기: {response.image_width}x{response.image_height}")
        print(f"  - 검출된 세그먼트 수: {len(response.segments)}")
        
        # 세그먼트 정보 출력
        for i, segment in enumerate(response.segments):
            print(f"\n  세그먼트 {i+1}:")
            print(f"    - ID: {segment.id}")
            print(f"    - 점수: {segment.score:.3f}")
            print(f"    - 면적: {segment.area:.1f} 픽셀")
            print(f"    - 바운딩박스: {segment.bbox}")
            print(f"    - 폴리곤 점 수: {len(segment.points)}")
            if segment.metadata:
                print(f"    - 원형도: {segment.metadata.get('circularity', 0):.3f}")
                print(f"    - 둘레: {segment.metadata.get('perimeter', 0):.1f}")
        
        # 정리
        os.unlink(image_path)
        print(f"\n✓ 임시 파일 정리 완료")
        
        return True
        
    except Exception as e:
        print(f"\n❌ SAM 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_model_loading():
    """모델 로딩 상태 확인"""
    print("=== 모델 로딩 상태 확인 ===\n")
    
    try:
        from src.model_loader import get_model
        
        # SAM2 모델 확인
        sam_model = get_model("sam2")
        if sam_model is None:
            print("⚠️  SAM2 모델이 로드되지 않았습니다")
            print("   - 모델 로딩을 먼저 수행해야 합니다")
            return False
        else:
            print("✓ SAM2 모델 로드 상태: 정상")
            print(f"  - 모델 타입: {type(sam_model)}")
            
            # 모델 속성 확인
            if hasattr(sam_model, 'model'):
                print(f"  - 내부 모델: {type(sam_model.model)}")
            if hasattr(sam_model, 'device'):
                print(f"  - 디바이스: {sam_model.device}")
            elif hasattr(sam_model, 'model') and hasattr(sam_model.model, 'device'):
                print(f"  - 디바이스: {sam_model.model.device}")
            
            return True
            
    except Exception as e:
        print(f"❌ 모델 로딩 확인 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    """메인 테스트 함수"""
    print("SAM Fixed 버전 테스트 시작\n")
    
    # 1. 모델 로딩 상태 확인
    model_ok = await test_model_loading()
    
    if not model_ok:
        print("\n⚠️  모델 로딩 문제로 인해 추론 테스트를 건너뜁니다")
        print("   Docker 컨테이너에서 모델을 먼저 로드해야 합니다")
        return
    
    print()
    
    # 2. SAM 추론 테스트
    sam_ok = await test_sam_fixed()
    
    # 결과 요약
    print(f"\n=== 테스트 결과 요약 ===")
    print(f"모델 로딩: {'✓ 성공' if model_ok else '❌ 실패'}")
    print(f"SAM 추론: {'✓ 성공' if sam_ok else '❌ 실패'}")
    
    if model_ok and sam_ok:
        print("\n🎉 모든 테스트가 성공했습니다!")
        print("   개선된 sam_inference.py가 정상 작동합니다!")
    else:
        print("\n⚠️  일부 테스트에서 문제가 발견되었습니다")

if __name__ == "__main__":
    asyncio.run(main())