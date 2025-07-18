#!/usr/bin/env python3
import sys
import os
import os
os.chdir('/Auto_Labeler/models/sam2')
sys.path.append('/Auto_Labeler/models/sam2')

import numpy as np
from PIL import Image
import torch

print("--- Final SAM2 Test ---")
print(f"Current working directory: {os.getcwd()}")

# SAM2 직접 로딩 테스트
try:
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    print("✓ SAM2 modules imported successfully")
    
    # Hydra 설정명 직접 사용
    checkpoint = "checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "sam2.1_hiera_l"  # 확장자 없이 설정명만
    
    print(f"Checkpoint: {checkpoint}")
    print(f"Config: {model_cfg}")
    
    # 파일 존재 확인
    if not os.path.exists(checkpoint):
        print(f"✗ Checkpoint file not found: {checkpoint}")
        # 다른 체크포인트 시도
        checkpoint = "checkpoints/sam2.1_hiera_small.pt"
        model_cfg = "sam2.1_hiera_s"
        print(f"Trying smaller model: {checkpoint}, {model_cfg}")
    else:
        print("✓ Checkpoint file exists")
    
    # SAM2 모델 빌드
    print("Building SAM2 model...")
    sam2_model = build_sam2(model_cfg, checkpoint)
    predictor = SAM2ImagePredictor(sam2_model)
    print("✓ SAM2 model built successfully")
    print(f"Model device: {next(sam2_model.parameters()).device}")
    
    # 테스트 이미지로 추론
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print(f"Test image shape: {test_image.shape}")
    
    predictor.set_image(test_image)
    print("✓ Image set successfully")
    
    # 점 좌표로 예측
    points = np.array([[320, 240]])  # 중앙점
    labels = np.array([1])
    
    print("Running inference...")
    masks, scores, _ = predictor.predict(
        point_coords=points,
        point_labels=labels,
        multimask_output=True,
    )
    
    print(f"✓ SAM2 inference successful!")
    print(f"Masks shape: {masks.shape}")
    print(f"Scores: {scores}")
    print(f"Number of masks: {len(masks)}")
    
    # 마스크 정보 출력
    for i, (mask, score) in enumerate(zip(masks, scores)):
        print(f"Mask {i}: shape={mask.shape}, score={score:.3f}, pixels={mask.sum()}")
    
    # 가장 좋은 마스크 선택
    best_mask_idx = np.argmax(scores)
    best_mask = masks[best_mask_idx]
    best_score = scores[best_mask_idx]
    print(f"\nBest mask: index={best_mask_idx}, score={best_score:.3f}")
    print(f"Best mask stats: min={best_mask.min()}, max={best_mask.max()}, sum={best_mask.sum()}")
    
except Exception as e:
    print(f"✗ Error in SAM2 test: {e}")
    import traceback
    traceback.print_exc()

print("\n--- Final test completed ---")