#!/usr/bin/env python3
import sys
import os
sys.path.append('/home/tykim/workspace/project/Auto_Labeler/src')

import numpy as np
from PIL import Image
import requests
import asyncio
import tempfile

# 모듈 임포트 테스트
try:
    from src.api.v3.schemas.sam_request import SAMRequest, Point, SAMResponse
    from src.api.v3.endpoints.sam_inference import sam_inference
    from src.model_loader import get_model
    print("✓ 모든 모듈을 성공적으로 임포트했습니다")
except Exception as e:
    print(f"✗ 모듈 임포트 오류: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

async def test_sam_api():
    """SAM API 직접 테스트"""
    
    print("\n--- SAM API 직접 테스트 ---")
    
    try:
        # 1. 테스트 이미지 생성 및 저장
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        pil_image = Image.fromarray(test_image)
        
        # 임시 파일로 저장
        with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp_file:
            pil_image.save(tmp_file.name)
            image_path = tmp_file.name
        
        print(f"✓ 테스트 이미지 생성: {image_path}")
        
        # 2. 로컬 파일 URL 생성 (file://) 
        file_url = f"file://{image_path}"
        
        # 3. SAM 요청 생성
        sam_request = SAMRequest(
            image_url=file_url,
            image_id="test_image_1",
            points=[Point(x=320, y=240, label=1)],  # 중앙점
            min_mask_area_percentage=1.0
        )
        
        print(f"✓ SAM 요청 생성")
        print(f"  - 이미지 URL: {sam_request.image_url}")
        print(f"  - 포인트: ({sam_request.points[0].x}, {sam_request.points[0].y})")
        print(f"  - 최소 면적: {sam_request.min_mask_area_percentage}%")
        
        # 4. SAM 추론 실행
        print("\n추론 실행 중...")
        response = await sam_inference(sam_request)
        
        print(f"✓ SAM 추론 성공!")
        print(f"  - 처리 시간: {response.processing_time:.3f}초")
        print(f"  - 이미지 크기: {response.image_width}x{response.image_height}")
        print(f"  - 검출된 세그먼트 수: {len(response.segments)}")
        
        # 5. 결과 세부 정보
        for i, segment in enumerate(response.segments):
            print(f"  - 세그먼트 {i+1}:")
            print(f"    ID: {segment.id}")
            print(f"    점수: {segment.score:.3f}")
            print(f"    면적: {segment.area:.1f} 픽셀")
            print(f"    바운딩박스: {segment.bbox}")
            print(f"    폴리곤 점 수: {len(segment.points)}")
            if segment.metadata:
                print(f"    메타데이터: {segment.metadata}")
        
        # 6. 정리
        os.unlink(image_path)
        print(f"✓ 임시 파일 정리 완료")
        
        return True
        
    except Exception as e:
        print(f"✗ SAM API 테스트 실패: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_model_loading():
    """모델 로딩 테스트"""
    print("\n--- 모델 로딩 테스트 ---")
    
    try:
        # SAM2 모델 로딩
        sam_model = get_model("sam2")
        if sam_model is None:
            print("✗ SAM2 모델 로딩 실패")
            return False
        else:
            print("✓ SAM2 모델 로딩 성공")
            print(f"  - 모델 타입: {type(sam_model)}")
            if hasattr(sam_model, 'device'):
                print(f"  - 디바이스: {sam_model.device}")
            return True
            
    except Exception as e:
        print(f"✗ 모델 로딩 오류: {e}")
        import traceback
        traceback.print_exc()
        return False

async def main():
    """메인 테스트 함수"""
    print("SAM API 테스트 시작\n")
    
    # 1. 모델 로딩 테스트
    model_ok = await test_model_loading()
    
    if not model_ok:
        print("\n⚠️  모델 로딩에 실패했습니다. API 테스트를 건너뜁니다.")
        return
    
    # 2. API 테스트
    api_ok = await test_sam_api()
    
    # 결과 요약
    print(f"\n--- 테스트 결과 ---")
    print(f"모델 로딩: {'✓ 성공' if model_ok else '✗ 실패'}")
    print(f"API 테스트: {'✓ 성공' if api_ok else '✗ 실패'}")
    
    if model_ok and api_ok:
        print("🎉 모든 테스트가 성공했습니다!")
    else:
        print("❌ 일부 테스트가 실패했습니다.")

if __name__ == "__main__":
    asyncio.run(main())