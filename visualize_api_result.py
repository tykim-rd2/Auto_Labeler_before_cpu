#!/usr/bin/env python3
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
from PIL import Image
import os

def visualize_sam2_result(image_path, api_result_json=None):
    """
    SAM2 API 결과를 시각화하는 함수
    
    Args:
        image_path: 원본 이미지 경로
        api_result_json: API 결과 JSON (None이면 샘플 결과 사용)
    """
    
    # 원본 이미지 로드
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image from {image_path}")
        return
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    height, width = image_rgb.shape[:2]
    
    print(f"Image loaded: {width}x{height}")
    
    # API 결과가 없으면 샘플 결과 생성
    if api_result_json is None:
        # 샘플 SAM2 결과 생성 (shapes 형태)
        api_result_json = {
            "imageId": "image-0",
            "imageUrl": "",
            "shapes": [
                {
                    "id": "sam2_seg0_1234_5678",
                    "type": "polygon",
                    "classId": "object", 
                    "className": "object",
                    "points": [
                        {"x": 80, "y": 80, "isHighlighted": False, "isSelected": False},
                        {"x": 120, "y": 80, "isHighlighted": False, "isSelected": False},
                        {"x": 140, "y": 120, "isHighlighted": False, "isSelected": False},
                        {"x": 120, "y": 140, "isHighlighted": False, "isSelected": False},
                        {"x": 80, "y": 140, "isHighlighted": False, "isSelected": False},
                        {"x": 60, "y": 120, "isHighlighted": False, "isSelected": False}
                    ],
                    "isClosed": True,
                    "metadata": {
                        "confidence": 0.85,
                        "predicted_iou": 0.92,
                        "is_separated": True,
                        "mask_area": 2400
                    }
                }
            ],
            "marks": [],
            "imageWidth": width,
            "imageHeight": height,
            "processing_times": {"total_duration_ms": 150.5},
            "total_detections": 1
        }
    
    # 시각화 준비
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. 원본 이미지
    axes[0].imshow(image_rgb)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # 2. 입력 포인트 표시
    axes[1].imshow(image_rgb)
    axes[1].set_title('Input Points')
    axes[1].plot(100, 100, 'ro', markersize=8, label='Input Point')
    axes[1].legend()
    axes[1].axis('off')
    
    # 3. 결과 마스크 오버레이
    overlay = image_rgb.copy()
    
    # 각 shape에 대해 마스크 생성 및 시각화
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    for i, shape in enumerate(api_result_json.get("shapes", [])):
        if shape["type"] == "polygon":
            # 폴리곤 점들 추출
            points = []
            for point in shape["points"]:
                points.append([int(point["x"]), int(point["y"])])
            
            if len(points) >= 3:
                # 폴리곤을 numpy 배열로 변환
                polygon = np.array(points, dtype=np.int32)
                
                # 마스크 생성
                mask = np.zeros((height, width), dtype=np.uint8)
                cv2.fillPoly(mask, [polygon], 255)
                
                # 컬러 오버레이 생성
                color = colors[i % len(colors)]
                colored_mask = np.zeros_like(overlay)
                colored_mask[mask > 0] = color
                
                # 투명도 적용하여 오버레이
                alpha = 0.4
                overlay = cv2.addWeighted(overlay, 1-alpha, colored_mask, alpha, 0)
                
                # 폴리곤 경계선 그리기
                cv2.polylines(overlay, [polygon], True, color, 2)
                
                # 라벨 텍스트 추가
                centroid_x = int(np.mean([p[0] for p in points]))
                centroid_y = int(np.mean([p[1] for p in points]))
                
                confidence = shape.get("metadata", {}).get("confidence", 0.0)
                label = f"{shape['className']} ({confidence:.2f})"
                
                cv2.putText(overlay, label, (centroid_x-30, centroid_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    
    axes[2].imshow(overlay)
    axes[2].set_title('SAM2 Segmentation Result')
    axes[2].axis('off')
    
    # 결과 정보 출력
    total_shapes = len(api_result_json.get("shapes", []))
    processing_time = api_result_json.get("processing_times", {}).get("total_duration_ms", 0)
    
    plt.suptitle(f'SAM2 API Result Visualization\n'
                f'Total Shapes: {total_shapes}, Processing Time: {processing_time:.1f}ms', 
                fontsize=14)
    
    plt.tight_layout()
    
    # 결과 저장
    output_path = '/home/tykim/workspace/project/Auto_Labeler/sam2_visualization.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Visualization saved to: {output_path}")
    
    # 결과 JSON 출력
    print("\nAPI Result JSON:")
    print(json.dumps(api_result_json, indent=2))

def load_api_result_from_file(json_file_path):
    """JSON 파일에서 API 결과 로드"""
    try:
        with open(json_file_path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"JSON file not found: {json_file_path}")
        return None
    except json.JSONDecodeError:
        print(f"Invalid JSON in file: {json_file_path}")
        return None

if __name__ == "__main__":
    # 테스트 이미지 경로
    image_path = "/home/tykim/workspace/project/Auto_Labeler/tests/proxy.jpg"
    
    # JSON 결과 파일이 있으면 로드, 없으면 샘플 사용
    json_file_path = "/home/tykim/workspace/project/Auto_Labeler/tests/api_result.json"
    api_result = load_api_result_from_file(json_file_path)
    
    # 시각화 실행
    visualize_sam2_result(image_path, api_result)