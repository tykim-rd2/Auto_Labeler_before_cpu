#!/usr/bin/env python3
import sys
import os
sys.path.append('/home/tykim/workspace/project/Auto_Labeler/src')
sys.path.append('/home/tykim/workspace/project/Auto_Labeler/models/sam2')

import numpy as np
from PIL import Image
import base64
import io
import torch

print("--- Direct SAM2 Test ---")

# SAM2 직접 로딩 테스트
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    print("✓ SAM2 modules imported successfully")
    
    # 실제 경로로 모델 로딩
    checkpoint = "/Auto_Labeler/models/sam2/checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "/Auto_Labeler/models/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml"
    
    print(f"Checkpoint: {checkpoint}")
    print(f"Config: {model_cfg}")
    
    # 파일 존재 확인
    if not os.path.exists(checkpoint):
        print(f"✗ Checkpoint file not found: {checkpoint}")
    else:
        print("✓ Checkpoint file exists")
        
    if not os.path.exists(model_cfg):
        print(f"✗ Config file not found: {model_cfg}")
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
    
except Exception as e:
    print(f"✗ Error in direct SAM2 test: {e}")
    import traceback
    traceback.print_exc()

print("\n--- Direct test completed ---")