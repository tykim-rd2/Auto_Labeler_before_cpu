# inference_enhanced.py - 기존 inference.py에 추가할 코드

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import cv2
import numpy as np
import requests
import json
import uuid
from src.model_loader import load_model, get_model, unload_model
import os
from datetime import datetime
import time
import csv
import logging

logger = logging.getLogger(__name__)
requests.packages.urllib3.disable_warnings(requests.packages.urllib3.exceptions.InsecureRequestWarning)

router = APIRouter()

class LabelingRequest(BaseModel):
    imageUrl: str
    classes: List[str]
    outputFormat: Optional[str] = "standard"  # "standard" or "shapes"
    imageWidth: Optional[int] = None  # shapes format용
    imageHeight: Optional[int] = None  # shapes format용
    imageId: Optional[str] = None  # shapes format용

def convert_inference_to_shapes(
    detections: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    image_id: str = "image-0",
    image_url: str = ""
) -> Dict[str, Any]:
    """YOLO inference 결과를 shapes format으로 변환"""
    shapes = []
    
    for detection in detections:
        mask_polygon = detection.get("mask_polygon")
        
        if not mask_polygon or len(mask_polygon) == 0:
            continue
            
        # UUID 생성 (22자리)
        shape_id = str(uuid.uuid4()).replace('-', '')[:22]
        
        # 클래스 정보
        class_name = detection.get("class_name", "unknown")
        
        # 좌표 포인트 변환
        points = []
        for i in range(0, len(mask_polygon), 2):
            if i + 1 < len(mask_polygon):
                x = float(mask_polygon[i])
                y = float(mask_polygon[i + 1])
                
                # 좌표 클리핑
                x = max(0, min(x, image_width))
                y = max(0, min(y, image_height))
                
                points.append({
                    "x": x,
                    "y": y,
                    "isHighlighted": False,
                    "isSelected": False
                })
        
        # 유효한 폴리곤인지 확인 (최소 3개 포인트)
        if len(points) >= 3:
            shape = {
                "id": shape_id,
                "type": "polygon", 
                "classId": class_name,
                "className": class_name,
                "points": points,
                "isClosed": True
            }
            shapes.append(shape)
    
    return {
        "imageId": image_id,
        "imageUrl": image_url,
        "shapes": shapes,
        "marks": [],
        "imageWidth": image_width,
        "imageHeight": image_height
    }

@router.post("/image/inference")
def auto_labeling_inference(request_data: LabelingRequest):
    """향상된 auto-labeling inference with flexible output format"""
    start_time = time.time()

    model = get_model()
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # 모델 클래스 설정
        model.set_classes(request_data.classes, model.get_text_pe(request_data.classes))
        
        request_time = time.time()
        
        # 이미지 다운로드
        response = requests.get(str(request_data.imageUrl), verify=False, timeout=30)
        response.raise_for_status()
        
        image_array = np.frombuffer(response.content, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if img is None or img.size == 0:
            raise HTTPException(status_code=400, detail="Invalid image data")
        
        download_time = time.time()
        
        # 실제 이미지 크기 가져오기
        actual_height, actual_width = img.shape[:2]
        logger.info(f"Original image shape: {img.shape}")
        
        # RGB 변환
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # YOLO 추론
        results = model.predict(
            img_rgb,
            imgsz=640,
            conf=0.25,  
            iou=0.5,   
            device="cpu",
            verbose=True, 
            save=False,
            show_boxes=False,
            show_labels=False
        )
        
        inference_time = time.time() 
        
        if not results:
            logger.warning("No results returned from model")
            
            # output format에 따른 빈 결과 반환
            if request_data.outputFormat == "shapes":
                return convert_inference_to_shapes(
                    detections=[],
                    image_width=request_data.imageWidth or actual_width,
                    image_height=request_data.imageHeight or actual_height,
                    image_id=request_data.imageId or "image-0",
                    image_url=request_data.imageUrl
                )
            else:
                return {"message": "Model returned empty results", "detections": []}
        
        result = results[0]
        
        if not hasattr(result, 'boxes') or result.boxes is None or len(result.boxes) == 0:
            logger.warning("No detections found")
            
            # output format에 따른 빈 결과 반환
            if request_data.outputFormat == "shapes":
                return convert_inference_to_shapes(
                    detections=[],
                    image_width=request_data.imageWidth or actual_width,
                    image_height=request_data.imageHeight or actual_height,
                    image_id=request_data.imageId or "image-0", 
                    image_url=request_data.imageUrl
                )
            else:
                return {
                    "message": "No objects detected",
                    "detections": [],
                    "debug_info": {
                        "image_shape": img.shape,
                        "model_classes": list(model.names.values()) if hasattr(model, 'names') else [],
                        "requested_classes": request_data.classes
                    }
                }

        # 탐지 결과 처리
        detections = []
        boxes = result.boxes
        masks = getattr(result, 'masks', None)
        names = model.names
        
        for i in range(len(boxes)):
            box_coords = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = map(int, box_coords)
            
            class_id = int(boxes.cls[i].cpu().numpy())
            class_name = names[class_id]
            confidence = float(boxes.conf[i].cpu().numpy())
            
            detection_data = {
                "class_name": class_name,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "mask_polygon": None
            }
            
            # 마스크 처리
            if masks is not None and hasattr(masks, 'xy') and i < len(masks.xy):
                try:
                    mask_points = masks.xy[i]
                    if len(mask_points) > 0:
                        contour = np.array(mask_points, dtype=np.int32).reshape((-1, 1, 2))
                        detection_data["mask_polygon"] = contour.squeeze().tolist()
                except Exception as mask_error:
                    logger.error(f"Mask processing error: {mask_error}")
            
            detections.append(detection_data)
        
        end_time = time.time()

        # 성능 시간 측정
        processing_times = {
            "total_duration_ms": (end_time - start_time) * 1000,
            "request_to_download_ms": (download_time - request_time) * 1000,
            "inference_ms": (inference_time - download_time) * 1000,
            "post_processing_ms": (end_time - inference_time) * 1000
        }

        # CSV 로그 저장
        log_path = "./src/test_results/performance_log.csv"
        file_exists = os.path.isfile(log_path)
        with open(log_path, 'a', newline='') as csvfile:
            fieldnames = ['timestamp', 'total_duration_ms', 'request_to_download_ms', 'inference_ms', 'post_processing_ms', 'output_format']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()
            
            log_data = {
                'timestamp': datetime.now().isoformat(),
                'output_format': request_data.outputFormat
            }
            log_data.update(processing_times)
            writer.writerow(log_data)

        # Output format에 따른 결과 반환
        if request_data.outputFormat == "shapes":
            # shapes format으로 변환
            shapes_result = convert_inference_to_shapes(
                detections=detections,
                image_width=request_data.imageWidth or actual_width,
                image_height=request_data.imageHeight or actual_height,
                image_id=request_data.imageId or "image-0",
                image_url=request_data.imageUrl
            )
            
            # 처리 시간 정보 추가
            shapes_result["processing_times"] = processing_times
            shapes_result["total_detections"] = len(detections)
            
            return shapes_result
            
        else:
            # 기존 standard format
            return {
                "detections": detections,
                "total_objects": len(detections),
                "model_info": {
                    "classes": list(names.values()),
                    "device": str(model.device)
                },
                "processing_times": processing_times
            }
        
    except Exception as e:
        logger.error(f"Inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

# 새로운 shapes 전용 엔드포인트 (선택사항)
@router.post("/image/inference/shapes")
def auto_labeling_inference_shapes(request_data: LabelingRequest):
    """Shapes format 전용 auto-labeling endpoint"""
    # outputFormat을 강제로 "shapes"로 설정
    request_data.outputFormat = "shapes"
    return auto_labeling_inference(request_data)

# Douglas-Peucker 최적화가 포함된 향상된 변환 함수
def douglas_peucker_simplify(points: List[tuple], epsilon: float = 2.0) -> List[tuple]:
    """Douglas-Peucker 알고리즘으로 폴리곤 단순화"""
    if len(points) <= 2:
        return points
    
    def perpendicular_distance(point: tuple, line_start: tuple, line_end: tuple) -> float:
        """점과 직선 사이의 수직 거리 계산"""
        x0, y0 = point
        x1, y1 = line_start
        x2, y2 = line_end
        
        numerator = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
        denominator = ((y2 - y1) ** 2 + (x2 - x1) ** 2) ** 0.5
        
        return numerator / denominator if denominator > 0 else 0
    
    # 가장 먼 점과 거리 찾기
    max_distance = 0
    max_index = 0
    line_start = points[0]
    line_end = points[-1]
    
    for i in range(1, len(points) - 1):
        distance = perpendicular_distance(points[i], line_start, line_end)
        if distance > max_distance:
            max_distance = distance
            max_index = i
    
    # epsilon보다 큰 거리가 있으면 재귀적으로 분할
    if max_distance > epsilon:
        left_simplified = douglas_peucker_simplify(points[:max_index + 1], epsilon)
        right_simplified = douglas_peucker_simplify(points[max_index:], epsilon)
        return left_simplified[:-1] + right_simplified
    else:
        return [line_start, line_end]

def convert_inference_to_shapes_optimized(
    detections: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    image_id: str = "image-0",
    image_url: str = "",
    optimization_level: str = "medium"
) -> Dict[str, Any]:
    """Douglas-Peucker 최적화가 적용된 shapes 변환"""
    
    # 최적화 레벨별 설정
    optimization_config = {
        "high": {"epsilon": 1.0, "max_points": 400},    # 최고 품질
        "medium": {"epsilon": 2.0, "max_points": 200},  # 균형
        "low": {"epsilon": 4.0, "max_points": 100}      # 최고 성능
    }
    
    config = optimization_config.get(optimization_level, optimization_config["medium"])
    shapes = []
    
    for detection in detections:
        mask_polygon = detection.get("mask_polygon")
        
        if not mask_polygon or len(mask_polygon) < 6:  # 최소 3개 포인트
            continue
            
        # 평면 리스트를 좌표 튜플로 변환
        polygon_points = []
        for i in range(0, len(mask_polygon), 2):
            if i + 1 < len(mask_polygon):
                x = float(mask_polygon[i])
                y = float(mask_polygon[i + 1])
                polygon_points.append((x, y))
        
        if len(polygon_points) < 3:
            continue
            
        # 폐곡선 처리
        if polygon_points[0] != polygon_points[-1]:
            polygon_points.append(polygon_points[0])
            
        # Douglas-Peucker 최적화 적용
        simplified_points = douglas_peucker_simplify(polygon_points, config["epsilon"])
        
        # 여전히 너무 많은 포인트가 있으면 추가 단순화
        while len(simplified_points) > config["max_points"]:
            config["epsilon"] *= 1.5
            simplified_points = douglas_peucker_simplify(polygon_points, config["epsilon"])
        
        # 마지막 점이 첫 점과 같으면 제거 (폐곡선이므로)
        if len(simplified_points) > 1 and simplified_points[0] == simplified_points[-1]:
            simplified_points = simplified_points[:-1]
            
        if len(simplified_points) < 3:
            continue
            
        # UUID 생성 (22자리)
        shape_id = str(uuid.uuid4()).replace('-', '')[:22]
        
        # 클래스 정보
        class_name = detection.get("class_name", "unknown")
        
        # Frontend format으로 변환
        points = []
        for x, y in simplified_points:
            # 좌표 클리핑
            x = max(0, min(x, image_width))
            y = max(0, min(y, image_height))
            
            points.append({
                "x": x,
                "y": y,
                "isHighlighted": False,
                "isSelected": False
            })
        
        shape = {
            "id": shape_id,
            "type": "polygon",
            "classId": class_name,
            "className": class_name,
            "points": points,
            "isClosed": True
        }
        shapes.append(shape)
    
    return {
        "imageId": image_id,
        "imageUrl": image_url,
        "shapes": shapes,
        "marks": [],
        "imageWidth": image_width,
        "imageHeight": image_height,
        "optimization_applied": True,
        "optimization_level": optimization_level
    }

# 최적화된 shapes 엔드포인트
@router.post("/image/inference/shapes/optimized")
def auto_labeling_inference_shapes_optimized(request_data: LabelingRequest):
    """Douglas-Peucker 최적화가 적용된 shapes format endpoint"""
    start_time = time.time()

    model = get_model()
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # 모델 클래스 설정
        model.set_classes(request_data.classes, model.get_text_pe(request_data.classes))
        
        request_time = time.time()
        
        # 이미지 다운로드
        response = requests.get(str(request_data.imageUrl), verify=False, timeout=30)
        response.raise_for_status()
        
        image_array = np.frombuffer(response.content, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if img is None or img.size == 0:
            raise HTTPException(status_code=400, detail="Invalid image data")
        
        download_time = time.time()
        
        # 실제 이미지 크기 가져오기
        actual_height, actual_width = img.shape[:2]
        
        # RGB 변환
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # YOLO 추론
        results = model.predict(
            img_rgb,
            imgsz=640,
            conf=0.25,  
            iou=0.5,   
            device="cpu",
            verbose=True, 
            save=False,
            show_boxes=False,
            show_labels=False
        )
        
        inference_time = time.time()
        
        if not results or not hasattr(results[0], 'boxes') or results[0].boxes is None or len(results[0].boxes) == 0:
            return convert_inference_to_shapes_optimized(
                detections=[],
                image_width=request_data.imageWidth or actual_width,
                image_height=request_data.imageHeight or actual_height,
                image_id=request_data.imageId or "image-0",
                image_url=request_data.imageUrl
            )

        # 탐지 결과 처리
        result = results[0]
        detections = []
        boxes = result.boxes
        masks = getattr(result, 'masks', None)
        names = model.names
        
        for i in range(len(boxes)):
            box_coords = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = map(int, box_coords)
            
            class_id = int(boxes.cls[i].cpu().numpy())
            class_name = names[class_id]
            confidence = float(boxes.conf[i].cpu().numpy())
            
            detection_data = {
                "class_name": class_name,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "mask_polygon": None
            }
            
            # 마스크 처리
            if masks is not None and hasattr(masks, 'xy') and i < len(masks.xy):
                try:
                    mask_points = masks.xy[i]
                    if len(mask_points) > 0:
                        contour = np.array(mask_points, dtype=np.int32).reshape((-1, 1, 2))
                        detection_data["mask_polygon"] = contour.squeeze().tolist()
                except Exception as mask_error:
                    logger.error(f"Mask processing error: {mask_error}")
            
            detections.append(detection_data)
        
        optimization_start = time.time()
        
        # 최적화된 shapes format으로 변환
        shapes_result = convert_inference_to_shapes_optimized(
            detections=detections,
            image_width=request_data.imageWidth or actual_width,
            image_height=request_data.imageHeight or actual_height,
            image_id=request_data.imageId or "image-0",
            image_url=request_data.imageUrl,
            optimization_level="medium"  # 기본값
        )
        
        end_time = time.time()

        # 성능 시간 측정
        processing_times = {
            "total_duration_ms": (end_time - start_time) * 1000,
            "request_to_download_ms": (download_time - request_time) * 1000,
            "inference_ms": (inference_time - download_time) * 1000,
            "optimization_ms": (end_time - optimization_start) * 1000,
            "post_processing_ms": (end_time - inference_time) * 1000
        }
        
        # 처리 시간 정보 추가
        shapes_result["processing_times"] = processing_times
        shapes_result["total_detections"] = len(detections)
        
        return shapes_result
        
    except Exception as e:
        logger.error(f"Optimized inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Optimized inference failed: {str(e)}")