"""
SAM2 Interactive Segmentation API - Refactored Version
Clean, modular implementation with separated utilities
"""
import time
from fastapi import APIRouter, HTTPException
from typing import Optional
import logging

# Import utility modules
from ..utils.image_processing import base64_to_image, load_image_from_url_or_path, validate_image_dimensions
from ..utils.mask_processing import process_separated_masks, create_exclusion_mask
from ..utils.sam2_predictor import SAM2Predictor
from ..utils.response_formatter import convert_sam2_to_shapes, create_sam_response, create_segment_from_mask_result

# Import schemas (consolidated)
from ..schemas.sam_request import SAMRequest, SAMResponse
from ..schemas.sam2 import SAM2ShapesRequest, SAM2ShapesResponse

# Import cache utilities
from src.utils.image_cache import image_cache

logger = logging.getLogger(__name__)
router = APIRouter()

# Initialize SAM2 predictor lazily
sam2_predictor = None

def get_sam2_predictor():
    """SAM2 predictor 인스턴스를 지연 로딩으로 가져오기"""
    global sam2_predictor
    if sam2_predictor is None:
        sam2_predictor = SAM2Predictor()
    return sam2_predictor


@router.post("/sam/inference/shapes", response_model=SAM2ShapesResponse)
async def sam2_inference_shapes(input_data: SAM2ShapesRequest):
    """SAM2 추론 - shapes 포맷 출력 (리팩토링된 버전)"""
    try:
        start_time = time.time()
        
        # 이미지 처리
        image, image_url = _load_image_from_request(input_data)
        image_height, image_width, output_height, output_width = validate_image_dimensions(
            image, input_data.imageWidth, input_data.imageHeight
        )
        
        # 최소 마스크 면적 계산
        min_mask_area_pixels = (image_height * image_width) * (input_data.minMaskAreaPercentage / 100.0)
        
        # 프롬프트 준비 및 예측 수행
        predictor = get_sam2_predictor()
        point_coords, point_labels, box = predictor.prepare_prompts(
            input_data.points, input_data.boxes, input_data.bbox
        )
        
        masks, iou_predictions = predictor.predict(image, point_coords, point_labels, box)
        
        # 결과 처리
        detections = _process_masks_to_detections(
            masks, iou_predictions, input_data.classes, min_mask_area_pixels, image.shape
        )
        
        # 응답 생성
        inference_time = time.time() - start_time
        response = _create_shapes_response(
            detections, output_width, output_height, input_data.imageId, 
            image_url, inference_time, len(detections)
        )
        
        logger.info(f"SAM2 shapes inference completed: {len(detections)} detections in {inference_time:.3f}s")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"SAM2 shapes inference error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"SAM2 inference failed: {str(e)}")


@router.post("/sam/inference/avoid-polygons", response_model=SAMResponse)
async def sam2_inference_avoid_polygons(request: SAMRequest):
    """기존 polygon 영역을 피하는 SAM2 추론 (리팩토링된 버전)"""
    try:
        start_time = time.time()
        
        # 이미지 처리
        image, _ = load_image_from_url_or_path(request.image_url)
        image_height, image_width, _, _ = validate_image_dimensions(
            image, request.image_width, request.image_height
        )
        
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
        
        # 프롬프트 준비 및 예측 수행
        predictor = get_sam2_predictor()
        point_coords, point_labels, box = predictor.prepare_prompts(
            request.points, request.boxes
        )
        
        masks, iou_predictions = predictor.predict(image, point_coords, point_labels, box)
        
        # 마스크 처리 및 세그먼트 생성
        mask_results = predictor.process_masks(
            masks, iou_predictions, exclusion_mask, min_mask_area_pixels
        )
        
        segments = []
        for mask_result in mask_results:
            segment = create_segment_from_mask_result(
                mask_result, len(request.existing_shapes) if request.existing_shapes else 0
            )
            if segment:
                segments.append(segment)
        
        processing_time = time.time() - start_time
        
        # 응답 생성
        response = create_sam_response(
            request.image_id or "image-0",
            request.image_url,
            request.image_width or image_width,
            request.image_height or image_height,
            segments,
            processing_time
        )
        
        logger.info(f"SAM2 polygon avoidance completed: {len(segments)} segments in {processing_time:.3f}s")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"SAM2 polygon avoidance error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"SAM2 polygon avoidance failed: {str(e)}")


@router.post("/sam/inference/", response_model=SAM2ShapesResponse)
async def sam2_inference_compatibility(input_data: SAM2ShapesRequest):
    """SAM2 추론 - 호환성 유지"""
    return await sam2_inference_shapes(input_data)


@router.get("/cache/stats")
async def get_cache_stats():
    """이미지 캐시 통계 정보 반환"""
    return image_cache.get_stats()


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


@router.get("/health")
async def health_check():
    """SAM2 API 헬스체크"""
    global sam2_predictor
    
    status = {
        "status": "healthy",
        "api_version": "v0.03",
        "sam2_model_loaded": sam2_predictor is not None and sam2_predictor._model_loaded if sam2_predictor else False,
        "cache_enabled": True
    }
    
    try:
        # SAM2 모델 상태 체크 (실제로 로드하지는 않음)
        from src.model_loader import get_model
        # 모델 파일 존재 여부만 체크
        import os
        model_path = "/app/src/models/sam2/checkpoints/sam2.1_hiera_large.pt"
        status["sam2_model_file_exists"] = os.path.exists(model_path)
        
    except Exception as e:
        status["sam2_model_error"] = str(e)
    
    return status


# Helper functions for cleaner endpoint code

def _load_image_from_request(input_data: SAM2ShapesRequest) -> tuple:
    """요청에서 이미지 로드"""
    if input_data.image:
        # base64 이미지
        image = base64_to_image(input_data.image)
        image_url = ""
    elif input_data.imageUrl:
        # URL 또는 로컬 파일 경로 처리
        image, image_url = load_image_from_url_or_path(input_data.imageUrl)
    else:
        raise HTTPException(status_code=400, detail="Either image or imageUrl must be provided")
    
    return image, image_url


def _process_masks_to_detections(masks, iou_predictions, classes, min_mask_area_pixels, image_shape):
    """마스크를 detection 결과로 변환"""
    detections = []
    
    for idx, (mask, iou_pred) in enumerate(zip(masks, iou_predictions)):
        # 마스크를 numpy 배열로 변환
        if hasattr(mask, 'cpu'):
            mask_np = mask.cpu().numpy().astype('uint8')
        else:
            mask_np = mask.astype('uint8')
        
        # 기본 정보
        det_info = {
            "class_name": classes[0] if classes else "object",
            "confidence": float(iou_pred),
            "predicted_iou": float(iou_pred)
        }
        
        # 마스크 처리 및 분리
        processed_segments = process_separated_masks(
            det_info, mask_np, min_mask_area_pixels, image_shape
        )
        
        detections.extend(processed_segments)
    
    return detections


def _create_shapes_response(detections, width, height, image_id, image_url, inference_time, total_detections):
    """Shapes 응답 생성"""
    # processing_times 정보
    processing_times = {
        "total_duration_ms": inference_time * 1000,
        "inference_ms": inference_time * 1000,
        "post_processing_ms": 0
    }
    
    # shapes 포맷으로 변환
    shapes_result = convert_sam2_to_shapes(
        detections=detections,
        image_width=width,
        image_height=height,
        image_id=image_id,
        image_url=image_url
    )
    
    # 응답 생성
    return SAM2ShapesResponse(
        imageId=shapes_result["imageId"],
        imageUrl=shapes_result["imageUrl"],
        shapes=shapes_result["shapes"],
        marks=shapes_result["marks"],
        imageWidth=shapes_result["imageWidth"],
        imageHeight=shapes_result["imageHeight"],
        processing_times=processing_times,
        total_detections=total_detections
    )