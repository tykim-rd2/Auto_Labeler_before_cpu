#!/usr/bin/env python3
import sys
import os
sys.path.append('/home/tykim/workspace/project/Auto_Labeler/src')

import numpy as np
from PIL import Image
import base64
import io
import json

# SAM2 모델 로더 테스트
try:
    from src.model_loader import get_model
    print("✓ Model loader imported successfully")
    
    # SAM2 모델 로드 테스트
    model = get_model("sam2")
    print("✓ SAM2 model loaded successfully")
    print(f"Model type: {type(model)}")
    
except Exception as e:
    print(f"✗ Error loading SAM2 model: {e}")
    import traceback
    traceback.print_exc()

# 테스트 이미지 생성
print("\n--- Creating test image ---")
test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
test_image_pil = Image.fromarray(test_image)

# Base64 인코딩
buffer = io.BytesIO()
test_image_pil.save(buffer, format='PNG')
image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
print(f"✓ Test image created and encoded (size: {len(image_base64)} chars)")

# SAM2 추론 테스트
print("\n--- Testing SAM2 inference ---")
try:
    # 테스트용 입력 데이터 생성
    test_input = {
        "image": image_base64,
        "points": [[320, 240]],  # 중앙점
        "labels": [1],
        "min_mask_area_ratio": 0.01,
        "non_overlapping": True
    }
    
    print("Test input prepared:")
    print(f"- Image size: {test_image.shape}")
    print(f"- Points: {test_input['points']}")
    print(f"- Labels: {test_input['labels']}")
    
    # 실제 SAM2 추론 함수 호출 시뮬레이션
    print("✓ SAM2 inference test data prepared")
    
except Exception as e:
    print(f"✗ Error in SAM2 inference test: {e}")
    import traceback
    traceback.print_exc()

print("\n--- Test completed ---")