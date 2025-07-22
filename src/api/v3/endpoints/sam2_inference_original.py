import base64
import io
import os
import numpy as np
from PIL import Image
import torch
import time
import cv2
import uuid
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, Union
from src.model_loader import get_model
from src.utils.image_cache import image_cache
from src.api.v3.schemas.sam_request import SAMRequest, SAMResponse, ExistingShape
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

# inference.py와 동일한 스키마 정의
class SAM2Point(BaseModel):
    x: float
    y: float

class SAM2Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

class SAM2ShapesRequest(BaseModel):
    """SAM2 요청 (shapes 포맷)"""
    imageUrl: Optional[str] = None
    image: Optional[str] = None  # base64 encoded image
    imageId: Optional[str] = "image-0"
    imageWidth: Optional[int] = None
    imageHeight: Optional[int] = None
    points: Optional[Union[List[SAM2Point], List[List[float]]]] = None
    boxes: Optional[Union[List[SAM2Box], List[List[float]]]] = None
    bbox: Optional[List[float]] = None
    classes: Optional[List[str]] = ["object"]  # 기본 클래스
    minMaskAreaPercentage: Optional[float] = 5.0
    outputFormat: Optional[str] = "shapes"  # "shapes" 또는 "standard"

class ShapePoint(BaseModel):
    """Shape의 점 정보"""
    x: float
    y: float
    isHighlighted: bool = False
    isSelected: bool = False

class Shape(BaseModel):
    """Shape 정보"""
    id: str
    type: str = "polygon"
    classId: str
    className: str
    points: List[ShapePoint]
    isClosed: bool = True
    metadata: Optional[Dict[str, Any]] = None

class SAM2ShapesResponse(BaseModel):
    """SAM2 응답 (shapes 포맷)"""
    imageId: str
    imageUrl: str = ""
    shapes: List[Shape]
    marks: List[Any] = []
    imageWidth: int
    imageHeight: int
    processing_times: Optional[Dict[str, float]] = None
    total_detections: Optional[int] = None

def process_separated_masks(det, non_overlapping_mask, min_mask_area_pixels, image_shape):
    """분리된 마스크를 개별적으로 처리 (inference.py와 동일한 로직)"""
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
        epsilon = max(0.0001, 0.0005) * perimeter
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
        
        # 9. 고유 ID 생성
        contour_id = f"sam2_seg{idx}_{int(area)}_{int(time.time()*1000)%10000}"
        
        detection_data = {
            "class_name": det.get("class_name", "object"),
            "confidence": det.get("confidence", det.get("predicted_iou", 0.8)),
            "bbox": [x, y, x + w, y + h],
            "mask_polygon": polygon_points,
            "mask_area": area,
            "mask_perimeter": perimeter,
            "circularity": circularity,
            "contour_id": contour_id,
            "is_separated": True,
            "segment_index": idx,
            "predicted_iou": det.get("predicted_iou", 0.8)
        }
        separated_detections.append(detection_data)
        
        # 디버깅 로그
        logger.debug(f"Processed separated mask: {contour_id}, area={area:.1f}, points={len(polygon_points)}")
    
    return separated_detections

def convert_sam2_to_shapes(
    detections: List[Dict[str, Any]],
    image_width: int,
    image_height: int,
    image_id: str = "image-0",
    image_url: str = ""
) -> Dict[str, Any]:
    """SAM2 결과를 shapes format으로 변환 (inference.py와 동일한 구조)"""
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
        class_name = detection.get("class_name", "object")
        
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
                    
                    points.append(ShapePoint(
                        x=x,
                        y=y,
                        isHighlighted=False,
                        isSelected=False
                    ))
        else:
            # 기존 형태: [x1, y1, x2, y2, ...]
            for i in range(0, len(mask_polygon), 2):
                if i + 1 < len(mask_polygon):
                    x = float(mask_polygon[i])
                    y = float(mask_polygon[i + 1])
                    
                    # 좌표 클리핑
                    x = max(0, min(x, image_width))
                    y = max(0, min(y, image_height))
                    
                    points.append(ShapePoint(
                        x=x,
                        y=y,
                        isHighlighted=False,
                        isSelected=False
                    ))
        
        # 유효한 폴리곤인지 확인 (최소 3개 포인트)
        if len(points) >= 3:
            shape = Shape(
                id=shape_id,
                type="polygon", 
                classId=class_name,
                className=class_name,
                points=points,
                isClosed=True,
                metadata={
                    "confidence": detection.get("confidence", 0.0),
                    "predicted_iou": detection.get("predicted_iou", 0.0),
                    "is_separated": detection.get("is_separated", False),
                    "segment_index": detection.get("segment_index", 0),
                    "mask_area": detection.get("mask_area", 0),
                    "circularity": detection.get("circularity", 0)
                }
            )
            shapes.append(shape)
    
    return {
        "imageId": image_id,
        "imageUrl": image_url,
        "shapes": shapes,
        "marks": [],
        "imageWidth": image_width,
        "imageHeight": image_height
    }

def create_exclusion_mask(existing_shapes: List[ExistingShape], image_width: int, image_height: int) -> np.ndarray:
    """기존 polygon 영역들을 제외하는 마스크 생성"""
    if not existing_shapes:
        return np.ones((image_height, image_width), dtype=np.uint8)
    
    # 전체 이미지를 허용 영역으로 초기화 (1 = 허용, 0 = 제외)
    exclusion_mask = np.ones((image_height, image_width), dtype=np.uint8)
    
    for shape in existing_shapes:
        if shape.type != "polygon" or not shape.points:
            continue
            
        # polygon 포인트 변환
        polygon_points = []
        for point in shape.points:
            x = int(np.clip(point.get('x', 0), 0, image_width - 1))
            y = int(np.clip(point.get('y', 0), 0, image_height - 1))
            polygon_points.append([x, y])
        
        if len(polygon_points) >= 3:
            # polygon 영역을 마스크에서 제외 (0으로 설정)
            polygon_array = np.array(polygon_points, dtype=np.int32)
            cv2.fillPoly(exclusion_mask, [polygon_array], 0)
            
            logger.info(f"Excluded existing polygon: {shape.className} with {len(polygon_points)} points")
    
    return exclusion_mask

def filter_mask_by_exclusion(mask: np.ndarray, exclusion_mask: np.ndarray) -> np.ndarray:
    """SAM2 마스크에서 기존 polygon 영역 제거"""
    # SAM2 마스크와 exclusion 마스크의 교집합만 유지
    filtered_mask = mask & exclusion_mask
    return filtered_mask

def extract_polygon_edges(mask: np.ndarray, approx_epsilon: float = 0.002) -> List[List[float]]:
    """마스크에서 polygon edge 좌표 추출"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return []
    
    # 가장 큰 컨투어 선택
    largest_contour = max(contours, key=cv2.contourArea)
    
    # contour 단순화
    perimeter = cv2.arcLength(largest_contour, True)
    epsilon = approx_epsilon * perimeter
    simplified_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    # 좌표 변환: (n, 1, 2) -> [[x, y], [x, y], ...]
    if simplified_contour.ndim == 3 and simplified_contour.shape[2] == 2:
        edge_points = simplified_contour.squeeze().tolist()
    else:
        edge_points = simplified_contour.tolist()
    
    # 최소 3개 포인트 보장
    if len(edge_points) < 3:
        edge_points = largest_contour.squeeze().tolist()
    
    return edge_points

def base64_to_image(base64_str: str) -> np.ndarray:
    """Base64 문자열을 이미지로 변환"""
    try:
        # Base64 디코딩
        img_data = base64.b64decode(base64_str)
        # 이미지 열기
        img = Image.open(io.BytesIO(img_data))
        # RGB로 변환
        img = img.convert('RGB')
        # numpy 배열로 변환
        return np.array(img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")

@router.post("/sam/inference/shapes", response_model=SAM2ShapesResponse)
async def sam2_inference_shapes(input_data: SAM2ShapesRequest):
    """SAM2 추론 - shapes 포맷 출력 (inference.py와 동일한 구조)"""
    try:
        start_time = time.time()
        
        # 모델 가져오기
        predictor = get_model(model_type="sam2")
        if predictor is None:
            raise HTTPException(status_code=500, detail="Failed to load SAM2 model")

        # 이미지 처리
        if input_data.image:
            # base64 이미지
            image = base64_to_image(input_data.image)
            image_url = ""
        elif input_data.imageUrl:
            # URL 또는 로컬 파일 경로 처리
            
            # 로컬 파일 경로인지 확인
            if os.path.isabs(input_data.imageUrl) or os.path.exists(input_data.imageUrl):
                # 로컬 파일 경로인 경우
                logger.info(f"Loading image from local file: {input_data.imageUrl}")
                if not os.path.exists(input_data.imageUrl):
                    raise FileNotFoundError(f"Image file not found: {input_data.imageUrl}")
                
                # PIL로 이미지 로드
                img = Image.open(input_data.imageUrl)
                img = img.convert('RGB')
                image = np.array(img)
            else:
                # URL인 경우 - 캐시 시스템 사용
                logger.info(f"Processing image URL: {input_data.imageUrl}")
                image, cache_hit = image_cache.get_image(input_data.imageUrl)
                
                if image is None:
                    raise HTTPException(status_code=400, detail="Failed to load image from URL")
                
                # 캐시 히트 로깅
                if cache_hit:
                    logger.info(f"Cache hit for URL: {input_data.imageUrl}")
                else:
                    logger.info(f"Downloaded and cached URL: {input_data.imageUrl}")
            
            image_url = input_data.imageUrl
        else:
            raise HTTPException(status_code=400, detail="Either image or imageUrl must be provided")
        
        image_height, image_width = image.shape[:2]
        
        # 요청에서 지정한 크기가 있으면 사용, 없으면 실제 이미지 크기 사용
        output_width = input_data.imageWidth or image_width
        output_height = input_data.imageHeight or image_height
        
        # 최소 마스크 면적 계산
        min_mask_area_pixels = (image_height * image_width) * (input_data.minMaskAreaPercentage / 100.0)
        
        # 입력 프롬프트 준비
        point_coords = None
        point_labels = None
        box = None
        
        # 포인트 프롬프트 처리
        if input_data.points and len(input_data.points) > 0:
            if isinstance(input_data.points[0], list):
                # 배열 포맷: [[x, y], [x, y], ...]
                point_coords = np.array(input_data.points)
            else:
                # 객체 포맷: [{"x": x, "y": y}, ...]
                point_coords = np.array([[p.x, p.y] for p in input_data.points])
            point_labels = np.array([1] * len(point_coords))
            
        # 박스 프롬프트 처리
        if input_data.bbox is not None:
            box = np.array(input_data.bbox)
        elif input_data.boxes and len(input_data.boxes) > 0:
            if isinstance(input_data.boxes[0], list):
                box = np.array(input_data.boxes[0])
            else:
                first_box = input_data.boxes[0]
                box = np.array([first_box.x1, first_box.y1, first_box.x2, first_box.y2])
        
        # 최소한 하나의 프롬프트는 있어야 함
        if point_coords is None and box is None:
            raise HTTPException(status_code=400, detail="At least one of points, boxes, or bbox must be provided")

        # SAM2 추론 수행
        device = next(predictor.model.parameters()).device
        
        # 예측 파라미터 준비
        predict_kwargs = {"multimask_output": True}
        
        if point_coords is not None and point_labels is not None:
            predict_kwargs["point_coords"] = point_coords
            predict_kwargs["point_labels"] = point_labels
            
        if box is not None:
            predict_kwargs["box"] = box
        
        # 추론 실행
        if device.type == "cuda":
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                predictor.set_image(image)
                masks, iou_predictions, _ = predictor.predict(**predict_kwargs)
        else:
            with torch.inference_mode():
                predictor.set_image(image)
                masks, iou_predictions, _ = predictor.predict(**predict_kwargs)
        
        # 메모리 정리
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 결과 처리
        detections = []
        for idx, (mask, iou_pred) in enumerate(zip(masks, iou_predictions)):
            # 마스크를 numpy 배열로 변환
            if hasattr(mask, 'cpu'):
                mask_np = mask.cpu().numpy().astype(np.uint8)
            else:
                mask_np = mask.astype(np.uint8)
            
            # 기본 정보
            det_info = {
                "class_name": input_data.classes[0] if input_data.classes else "object",
                "confidence": float(iou_pred),
                "predicted_iou": float(iou_pred)
            }
            
            # 마스크 처리 및 분리
            processed_segments = process_separated_masks(
                det_info,
                mask_np,
                min_mask_area_pixels,
                image.shape
            )
            
            detections.extend(processed_segments)
        
        inference_time = time.time() - start_time
        
        # processing_times 정보
        processing_times = {
            "total_duration_ms": inference_time * 1000,
            "inference_ms": inference_time * 1000,
            "post_processing_ms": 0
        }
        
        # shapes 포맷으로 변환
        shapes_result = convert_sam2_to_shapes(
            detections=detections,
            image_width=output_width,
            image_height=output_height,
            image_id=input_data.imageId,
            image_url=image_url
        )
        
        # 응답 생성
        response = SAM2ShapesResponse(
            imageId=shapes_result["imageId"],
            imageUrl=shapes_result["imageUrl"],
            shapes=shapes_result["shapes"],
            marks=shapes_result["marks"],
            imageWidth=shapes_result["imageWidth"],
            imageHeight=shapes_result["imageHeight"],
            processing_times=processing_times,
            total_detections=len(detections)
        )
        
        logger.info(f"SAM2 shapes inference completed: {len(detections)} detections in {inference_time:.3f}s")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.error(f"SAM2 shapes inference error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"SAM2 inference failed: {str(e)}")

# 기존 호환성을 위한 엔드포인트
@router.post("/sam/inference/", response_model=SAM2ShapesResponse)
async def sam2_inference_compatibility(input_data: SAM2ShapesRequest):
    """SAM2 추론 - 호환성 유지"""
    return await sam2_inference_shapes(input_data)

# 캐시 관리 엔드포인트
@router.get("/cache/stats")
async def get_cache_stats():
    """이미지 캐시 통계 정보 반환"""
    return image_cache.get_stats()

@router.post("/sam/inference/avoid-polygons", response_model=SAMResponse)
async def sam2_inference_avoid_polygons(request: SAMRequest):
    """기존 polygon 영역을 피하는 SAM2 추론"""
    try:
        start_time = time.time()
        
        # 모델 가져오기
        predictor = get_model(model_type="sam2")
        if predictor is None:
            raise HTTPException(status_code=500, detail="Failed to load SAM2 model")

        # 이미지 처리 (URL 또는 로컬 파일)
        if os.path.isabs(request.image_url) or os.path.exists(request.image_url):
            # 로컬 파일 경로
            logger.info(f"Loading image from local file: {request.image_url}")
            if not os.path.exists(request.image_url):
                raise FileNotFoundError(f"Image file not found: {request.image_url}")
            
            img = Image.open(request.image_url)
            img = img.convert('RGB')
            image = np.array(img)
        else:
            # URL에서 이미지 다운로드
            logger.info(f"Processing image URL: {request.image_url}")
            image, cache_hit = image_cache.get_image(request.image_url)
            
            if image is None:
                raise HTTPException(status_code=400, detail="Failed to load image from URL")
        
        image_height, image_width = image.shape[:2]
        
        # 기존 polygon 영역 제외 마스크 생성
        exclusion_mask = None
        if request.avoid_existing_polygons and request.existing_shapes:
            exclusion_mask = create_exclusion_mask(
                request.existing_shapes, 
                request.image_width or image_width,
                request.image_height or image_height
            )
            logger.info(f"Created exclusion mask for {len(request.existing_shapes)} existing polygons")
        
        # 최소 마스크 면적 계산
        min_mask_area_pixels = (image_height * image_width) * (request.min_mask_area_percentage / 100.0)
        
        # 입력 프롬프트 준비
        point_coords = None
        point_labels = None
        box = None
        
        # 포인트 프롬프트 처리
        if request.points and len(request.points) > 0:
            point_coords = np.array([[p.x, p.y] for p in request.points])
            point_labels = np.array([p.label for p in request.points])
            
        # 박스 프롬프트 처리
        if request.boxes and len(request.boxes) > 0:
            first_box = request.boxes[0]
            box = np.array([first_box.x1, first_box.y1, first_box.x2, first_box.y2])
        
        # 최소한 하나의 프롬프트는 있어야 함
        if point_coords is None and box is None:
            raise HTTPException(status_code=400, detail="At least one of points or boxes must be provided")

        # SAM2 추론 수행
        device = next(predictor.model.parameters()).device
        
        predict_kwargs = {"multimask_output": True}
        
        if point_coords is not None and point_labels is not None:
            predict_kwargs["point_coords"] = point_coords
            predict_kwargs["point_labels"] = point_labels
            
        if box is not None:
            predict_kwargs["box"] = box
        
        # 추론 실행
        if device.type == "cuda":
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                predictor.set_image(image)
                masks, iou_predictions, _ = predictor.predict(**predict_kwargs)
        else:
            with torch.inference_mode():
                predictor.set_image(image)
                masks, iou_predictions, _ = predictor.predict(**predict_kwargs)
        
        # 메모리 정리
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 결과 처리
        segments = []
        for idx, (mask, iou_pred) in enumerate(zip(masks, iou_predictions)):
            # 마스크를 numpy 배열로 변환
            if hasattr(mask, 'cpu'):
                mask_np = mask.cpu().numpy().astype(np.uint8)
            else:
                mask_np = mask.astype(np.uint8)
            
            # 기존 polygon 영역 제외
            if exclusion_mask is not None:
                mask_np = filter_mask_by_exclusion(mask_np, exclusion_mask)
            
            # 마스크 면적 확인
            mask_area = np.sum(mask_np)
            if mask_area < min_mask_area_pixels:
                logger.info(f"Skipping small mask: area={mask_area:.1f} < min={min_mask_area_pixels:.1f}")
                continue
            
            # polygon edge 좌표 추출
            edge_points = extract_polygon_edges(mask_np)
            
            if len(edge_points) < 3:
                logger.warning(f"Skipping mask with insufficient edge points: {len(edge_points)}")
                continue
            
            # 바운딩 박스 계산
            x_coords = [p[0] for p in edge_points]
            y_coords = [p[1] for p in edge_points]
            bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
            
            # 세그먼트 생성
            segment = {
                "id": f"sam2_avoid_{idx}_{int(time.time()*1000)%10000}",
                "score": float(iou_pred),
                "area": float(mask_area),
                "bbox": bbox,
                "points": edge_points,
                "metadata": {
                    "avoided_polygons": len(request.existing_shapes) if request.existing_shapes else 0,
                    "exclusion_applied": exclusion_mask is not None,
                    "original_iou": float(iou_pred)
                }
            }
            segments.append(segment)
        
        processing_time = time.time() - start_time
        
        # 응답 생성
        response = SAMResponse(
            image_id=request.image_id or "image-0",
            image_url=request.image_url,
            image_height=request.image_height or image_height,
            image_width=request.image_width or image_width,
            segments=segments,
            processing_time=processing_time
        )
        
        logger.info(f"SAM2 polygon avoidance completed: {len(segments)} segments in {processing_time:.3f}s")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.error(f"SAM2 polygon avoidance error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"SAM2 polygon avoidance failed: {str(e)}")

@router.delete("/cache/clear")
async def clear_cache():
    """캐시 전체 삭제"""
    try:
        image_cache.clear_cache()
        logger.info("Cache cleared successfully")
        return {"message": "Cache cleared successfully"}
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")