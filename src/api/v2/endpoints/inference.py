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
import asyncio

logger = logging.getLogger(__name__)
requests.packages.urllib3.disable_warnings(requests.packages.urllib3.exceptions.InsecureRequestWarning)

router = APIRouter()

# 추론 요청을 순차적으로 처리하기 위한 큐
inference_queue = asyncio.Queue(maxsize=30)
inference_is_running = False  # 추론 작업 상태 플래그
inference_lock = asyncio.Lock() # 플래그 접근을 동기화하기 위한 락

class LabelingRequest(BaseModel):
    imageUrl: str
    classes: List[str]
    outputFormat: Optional[str] = "shapes"  # "standard" or "shapes"
    imageWidth: Optional[int] = None  # shapes format용
    imageHeight: Optional[int] = None  # shapes format용
    imageId: Optional[str] = None  # shapes format용
    minMaskAreaPercentage: Optional[float] = 5.0 # 이미지 면적 대비 최소 마스크 비율 (%) #5%

def process_separated_masks(det, non_overlapping_mask, min_mask_area_pixels, image_shape):
    """분리된 마스크를 개별적으로 처리 (노이즈 제거 포함)"""
    # 1. 모폴로지 연산으로 노이즈 제거
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # Opening: 작은 노이즈 제거
    cleaned_mask = cv2.morphologyEx(non_overlapping_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    # Closing: 작은 구멍 메우기
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    # 2. 컨투어 찾기
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    separated_detections = []
    # 3. 각 컨투어 처리
    for idx, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        # 면적 필터링
        if contour.shape[0] < 3 or area < min_mask_area_pixels:
            continue
        # 4. 컨투어 유효성 검사
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        # 5. 형태 복잡도 체크 (circularity ratio)
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.001:  # 너무 복잡한 형태는 제외
            continue
        # 6. 바운딩 박스 계산
        x, y, w, h = cv2.boundingRect(contour)
        # 바운딩 박스 유효성 검사
        if w < 5 or h < 5:  # 너무 작은 바운딩 박스 제외
            continue
        # 7. 컨투어 단순화 (adaptive epsilon)
        epsilon = max(0.0001, 0.0005) * perimeter  # 더 적응적인 epsilon ,max parameter
        simplified_contour = cv2.approxPolyDP(contour, epsilon, True)
        
        # 단순화 후에도 최소 점 개수 확인
        if len(simplified_contour) < 3:
            simplified_contour = contour
            
        # 8. 컨투어를 리스트로 변환 (안전한 변환)
        try:
            if simplified_contour.ndim == 3 and simplified_contour.shape[2] == 2:
                # (n, 1, 2) 형태를 (n, 2)로 변환
                polygon_points = simplified_contour.squeeze().tolist()
            else:
                polygon_points = simplified_contour.tolist()
                
            # 빈 리스트 또는 잘못된 형태 체크
            if not polygon_points or len(polygon_points) < 3:
                continue
                
        except Exception as e:
            logger.warning(f"Failed to convert contour to list: {e}")
            continue
        
        # 9. 고유 ID 생성 (더 구체적)
        contour_id = f"{det['class_name']}_seg{idx}_{int(area)}_{int(time.time()*1000)%10000}"
        
        detection_data = {
            "class_name": det["class_name"],
            "confidence": det["confidence"],
            "bbox": [x, y, x + w, y + h],
            "mask_polygon": polygon_points,
            "mask_area": area,
            "mask_perimeter": perimeter,
            "circularity": circularity,
            "contour_id": contour_id,
            "is_separated": True,
            "segment_index": idx
        }
        separated_detections.append(detection_data)
        
        # 디버깅 로그
        logger.debug(f"Processed separated mask: {contour_id}, area={area:.1f}, points={len(polygon_points)}")
    
    return separated_detections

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
            
        # UUID 생성 (22자리) + contour_id가 있으면 사용
        if detection.get("contour_id"):
            shape_id = detection["contour_id"][:22]
        else:
            shape_id = str(uuid.uuid4()).replace('-', '')[:22]
        
        # 클래스 정보
        class_name = detection.get("class_name", "unknown")
        
        # 좌표 포인트 변환
        points = []
        # mask_polygon이 [[x, y], [x, y], ...] 형태인지 확인
        if mask_polygon and isinstance(mask_polygon[0], list):
            # 리스트 형태: [[x1, y1], [x2, y2], ...]
            for point in mask_polygon:
                if len(point) >= 2:
                    x = float(point[0])
                    y = float(point[1])
                    
                    # 좌표 클리핑
                    x = max(0, min(x, image_width))
                    y = max(0, min(y, image_height))
                    
                    points.append({
                        "x": x,
                        "y": y,
                        "isHighlighted": False,
                        "isSelected": False
                    })
        else:
            # 기존 형태: [x1, y1, x2, y2, ...]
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
                "isClosed": True,
                # 추가 메타데이터
                "metadata": {
                    "confidence": detection.get("confidence", 0.0),
                    "is_separated": detection.get("is_separated", False),
                    "segment_index": detection.get("segment_index", 0),
                    "mask_area": detection.get("mask_area", 0),
                    "circularity": detection.get("circularity", 0)
                }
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

def _perform_inference(request_data: LabelingRequest, model: Any) -> Dict[str, Any]:
    """실제 추론을 수행하는 동기 함수"""
    start_time = time.time()

    try:
        # 모델 클래스 설정 - 동적 클래스 변경 비활성화 (텐서 형태 불일치 방지)
        # model.set_classes(request_data.classes, model.get_text_pe(request_data.classes))
        logger.warning("Dynamic class setting disabled due to tensor shape mismatch. Using original model classes.")
        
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

        # 최소 마스크 면적 계산 (이미지 면적 대비 비율)
        min_mask_area_pixels = (actual_height * actual_width) * (request_data.minMaskAreaPercentage / 100.0) # 5.0%
        logger.info(f"Minimum mask area set to {min_mask_area_pixels:.2f} pixels ({request_data.minMaskAreaPercentage}%)")
        
        # RGB 변환
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # YOLO 추론
        results = model.predict(
            img_rgb,
            imgsz=640,
            conf=0.5,  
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
        
        result = results[0].cpu()
        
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

        # 탐지 결과 처리 (Mask 중첩 방지 로직 포함)
        detections = []
        
        # 1. 모든 탐지 결과를 confidence와 함께 추출
        raw_detections = []
        boxes = result.boxes
        masks = result.masks
        names = result.names
        
        if masks is not None:
            for i in range(len(boxes)):
                raw_detections.append({
                    "class_name": names[int(boxes.cls[i])],
                    "confidence": float(boxes.conf[i]),
                    "bbox": [int(c) for c in boxes.xyxy[i]],
                    "mask_polygon_raw": masks.xy[i]
                })

        # 2. Confidence를 기준으로 내림차순 정렬
        raw_detections.sort(key=lambda x: x['confidence'], reverse=True)

        # 3. Mask 중첩 해결 (개선된 분리 처리)
        union_mask = np.zeros(result.orig_shape, dtype=np.uint8)
        
        for det in raw_detections:
            poly = det["mask_polygon_raw"].astype(np.int32)
            
            current_mask = np.zeros(result.orig_shape, dtype=np.uint8)
            cv2.fillPoly(current_mask, [poly], 1)
            
            # 높은 confidence를 가진 마스크가 차지한 영역을 제외
            non_overlapping_mask = cv2.bitwise_and(current_mask, cv2.bitwise_not(union_mask))
            
            # 전체 마스크 영역을 union에 추가하여 다음 낮은 confidence 마스크가 참고하도록 함
            union_mask = cv2.bitwise_or(union_mask, current_mask)

            # 개선된 분리 마스크 처리 함수 사용
            separated_detections = process_separated_masks(
                det, 
                non_overlapping_mask, 
                min_mask_area_pixels,
                result.orig_shape
            )
            
            # 분리된 detection들을 전체 리스트에 추가
            detections.extend(separated_detections)
            
            logger.info(f"Class {det['class_name']}: {len(separated_detections)} separated segments found (confidence: {det['confidence']:.3f})")
        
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
            fieldnames = ['timestamp', 'total_duration_ms', 'request_to_download_ms', 'inference_ms', 'post_processing_ms', 'output_format', 'total_segments']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()
            
            log_data = {
                'timestamp': datetime.now().isoformat(),
                'output_format': request_data.outputFormat,
                "total_segments": len(detections)
            }
            log_data.update(processing_times)
            writer.writerow(log_data)

        # Output format에 따른 결과 반환
        final_result = None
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
            shapes_result["total_separated_segments"] = sum(1 for d in detections if d.get("is_separated"))
            
            final_result = shapes_result
            
        else:
            # 기존 standard format
            final_result = {
                "detections": detections,
                "total_objects": len(detections),
                "total_separated_segments": sum(1 for d in detections if d.get("is_separated")),
                "model_info": {
                    "classes": list(names.values()),
                    "device": str(model.device)
                },
                "processing_times": processing_times
            }

        # 최종 결과를 DEBUG 레벨로 로깅
        try:
            # ensure_ascii=False를 사용하여 유니코드(한글)가 깨지지 않도록 함
            result_log_str = json.dumps(final_result, indent=2, ensure_ascii=False)
            logger.debug(f"Inference Result:\n{result_log_str}")
        except TypeError as e:
            logger.error(f"Could not serialize result to JSON for logging: {e}")
            logger.debug(f"Raw inference result (not JSON serializable): {final_result}")
        
        return final_result
        
    except Exception as e:
        logger.error(f"Inference error: {e}", exc_info=True)
        # HTTP 예외는 그대로 전달, 그 외에는 500 에러로 변환
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

async def inference_worker():
    """백그라운드에서 실행되며 큐의 추론 요청을 순차적으로 처리하는 워커"""
    global inference_is_running
    logger.info("Inference worker started")
    model = get_model()
    if model is None:
        logger.error("Model not loaded, worker cannot start.")
        return

    while True:
        try:
            # 큐에서 요청 가져오기
            request_data, future = await inference_queue.get()
            
            # 작업 시작, 플래그 설정
            async with inference_lock:
                inference_is_running = True

            # 종료 신호 처리
            if request_data is None:
                logger.info("Shutdown signal received, stopping worker.")
                async with inference_lock:
                    inference_is_running = False # 종료 전 플래그 해제
                break

            logger.info("Processing new inference request from queue")
            
            # 동기 함수인 추론 로직을 별도 스레드에서 실행하여 이벤트 루프 블로킹 방지
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None, _perform_inference, request_data, model
            )
            future.set_result(result)

        except Exception as e:
            logger.error(f"Error in inference worker: {e}", exc_info=True)
            if 'future' in locals() and not future.done():
                future.set_exception(e)
        finally:
            # 작업 완료, 플래그 해제
            async with inference_lock:
                inference_is_running = False
            inference_queue.task_done()

@router.post("/image/inference")
async def auto_labeling_inference(request_data: LabelingRequest):
    """향상된 auto-labeling inference with flexible output format (비동기 및 큐 사용)"""
    async with inference_lock:
        if inference_is_running:
            raise HTTPException(status_code=429, detail="Inference is already in progress. Please try again later.")

    future = asyncio.Future()
    await inference_queue.put((request_data, future))
    
    try:
        result = await future
        return result
    except Exception as e:
        logger.error(f"API Error: Failed to get result from worker: {e}", exc_info=True)
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Inference process failed: {str(e)}")


# 새로운 shapes 전용 엔드포인트 (선택사항)
@router.post("/image/inference/shapes")
async def auto_labeling_inference_shapes(request_data: LabelingRequest):
    """Shapes format 전용 auto-labeling endpoint (비동기)"""
    # outputFormat을 강제로 "shapes"로 설정
    request_data.outputFormat = "shapes"
    return await auto_labeling_inference(request_data)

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