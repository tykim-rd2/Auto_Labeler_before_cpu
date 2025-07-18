import torch
import cv2
import numpy as np
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

def load_image(image_path):
    """이미지 로드 및 전처리"""
    # BGR 이미지 로드
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # BGR to RGB 변환
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

def init_sam2(checkpoint_path="./checkpoints/sam2.1_hiera_large.pt",
             config_path="configs/sam2.1/sam2.1_hiera_l.yaml"):
    """SAM2 모델 초기화"""
    predictor = SAM2ImagePredictor(build_sam2(config_path, checkpoint_path))
    return predictor

def predict_masks(predictor, image, input_points=None, input_boxes=None):
    """마스크 예측"""
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(image)
        
        # 입력 프롬프트 준비
        point_coords = None
        point_labels = None
        boxes = None
        
        if input_points:
            point_coords = np.array(input_points)
            point_labels = np.ones(len(input_points))
            
        if input_boxes:
            boxes = np.array(input_boxes)
        
        # 예측 수행 - None이 아닌 값만 전달
        predict_kwargs = {"multimask_output": True}
        
        # point_coords와 point_labels는 둘 다 있거나 둘 다 None이어야 함
        if point_coords is not None and point_labels is not None:
            predict_kwargs["point_coords"] = point_coords
            predict_kwargs["point_labels"] = point_labels
            
        # boxes는 독립적으로 사용 가능
        if boxes is not None:
            predict_kwargs["box"] = boxes
            
        masks, iou_predictions, low_res_logits = predictor.predict(**predict_kwargs)
        
        # 결과 정렬 (IoU 기준)
        sorted_indices = np.argsort(iou_predictions)[::-1]
        masks = masks[sorted_indices]
        print(masks)
        iou_predictions = iou_predictions[sorted_indices]
        low_res_logits = low_res_logits[sorted_indices]

        
        return masks, iou_predictions, low_res_logits

if __name__ == "__main__":
    # 예시 사용법
    image_path = "frame_01028.png"
    image = load_image(image_path)
    
    # 모델 초기화
    predictor = init_sam2()
    
    # 예시 입력 포인트
    input_points = [[100, 100], [200, 200]]  # 예시 좌표
    
    # 예측
    masks, iou_predictions, logits = predict_masks(predictor, image, input_points=input_points)
    
    print(f"Found {len(masks)} masks")
    print(f"IoU predictions: {iou_predictions}")
    
    # 결과 시각화 (첫 번째 마스크)
    if len(masks) > 0:
        mask = masks[0]
        visualized_mask = (mask * 255).astype(np.uint8)
        cv2.imwrite("output_mask.png", visualized_mask)
