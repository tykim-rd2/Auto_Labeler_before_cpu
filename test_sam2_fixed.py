#!/usr/bin/env python3
import sys
import os
import os
os.chdir('/Auto_Labeler/models/sam2')
sys.path.append('/Auto_Labeler/models/sam2')

import numpy as np
from PIL import Image
import torch

print("--- Fixed SAM2 Test ---")
print(f"Current working directory: {os.getcwd()}")

# SAM2 직접 로딩 테스트
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    print("✓ SAM2 modules imported successfully")
    
    # 상대 경로로 모델 로딩
    checkpoint = "checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "sam2_hiera_l.yaml"  # 루트 디렉터리의 설정 파일 사용
    
    print(f"Checkpoint: {checkpoint}")
    print(f"Config: {model_cfg}")
    
    # 파일 존재 확인
    if not os.path.exists(checkpoint):
        print(f"✗ Checkpoint file not found: {checkpoint}")
    else:
        print("✓ Checkpoint file exists")
        
    if not os.path.exists(model_cfg):
        print(f"✗ Config file not found: {model_cfg}")
        # 다른 설정 파일 시도
        model_cfg = "sam2/configs/sam2.1/sam2.1_hiera_l.yaml"
        print(f"Trying alternative config: {model_cfg}")
        if os.path.exists(model_cfg):
            print("✓ Alternative config file exists")
        else:
            print("✗ Alternative config file not found")
    else:
        print("✓ Config file exists")
    
    # SAM2 모델 빌드
    print("Building SAM2 model...")
    sam2_model = build_sam2(model_cfg, checkpoint)
    predictor = SAM2ImagePredictor(sam2_model)
    print("✓ SAM2 model built successfully")
    
    # 테스트 이미지로 추론
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print(f"Test image shape: {test_image.shape}")
    
    predictor.set_image(test_image)
    print("✓ Image set successfully")
    
    # 점 좌표로 예측
    points = np.array([[320, 240]])  # 중앙점
    labels = np.array([1])
    
    masks, scores, _ = predictor.predict(
        point_coords=points,
        point_labels=labels,
        multimask_output=True,
    )
    
    print(f"✓ Prediction successful!")
    print(f"Masks shape: {masks.shape}")
    print(f"Scores: {scores}")
    print(f"Number of masks: {len(masks)}")
    
    # 마스크 정보 출력
    for i, (mask, score) in enumerate(zip(masks, scores)):
        print(f"Mask {i}: shape={mask.shape}, score={score:.3f}, pixels={mask.sum()}")
    
except Exception as e:
    print(f"✗ Error in SAM2 test: {e}")
    import traceback
    traceback.print_exc()

print("\n--- Fixed test completed ---")