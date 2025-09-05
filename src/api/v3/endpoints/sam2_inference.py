"""
SAM2 Interactive Segmentation API - Refactored Version
Clean, modular implementation with separated utilities
"""
import time
import json
from fastapi import APIRouter, HTTPException
from typing import Optional, List, Dict, Any
import logging
import numpy as np
import cv2

# Import utility modules
from ..utils.image_processing import base64_to_image, load_image_from_url_or_path, validate_image_dimensions
from ..utils.mask_processing import (
    process_separated_masks, create_exclusion_mask, check_points_in_existing_polygons,
    create_exclusion_mask_cached, filter_mask_by_exclusion, clear_exclusion_mask_cache,
    get_exclusion_mask_cache_stats, merge_masks_with_shared_boundary
)
from ..utils.layered_mask_processor import process_layered_masks_v301
from ..utils.sam2_predictor import SAM2Predictor
from ..utils.response_formatter import convert_sam2_to_shapes, create_sam_response, create_segment_from_mask_result

# Import schemas (consolidated)
from ..schemas.sam_request import SAMRequest, SAMResponse
from ..schemas.sam2 import SAM2ShapesRequest, SAM2ShapesResponse

# Import cache utilities
from src.utils.image_cache import image_cache

# import contour simplification utility
from ..utils.contour_simplification import simplify_contour_refined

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
        # Request JSON 로깅 - 실제 들어오는 형식 확인
        logger.info("🔍 === SAM2 Inference Shapes Request ===")
        request_dict = input_data.model_dump()
        # 이미지 데이터는 너무 길어서 제외
        if 'image' in request_dict and request_dict['image']:
            request_dict['image'] = f"[base64 data: {len(request_dict['image'])} chars]"
        logger.info(f"Request JSON: {json.dumps(request_dict, indent=2, ensure_ascii=False)}")
        logger.info("=========================================")
        print("🔍 === SAM2 Inference Shapes Request ===")
        print(f"Request JSON: {json.dumps(request_dict, indent=2, ensure_ascii=False)}")
        print("=========================================")
        
        logger.info(f"Received SAM2 shapes inference request: {input_data.dict(exclude={'image'})}")
        start_time = time.time()
        
        # 이미지 처리
        image, image_url = _load_image_from_request(input_data)
        image_height, image_width, output_height, output_width = validate_image_dimensions(
            image, input_data.imageWidth, input_data.imageHeight
        )
        
        # 최소 마스크 면적 계산
        min_mask_area_pixels = 1024 #(image_height * image_width) * (input_data.minMaskAreaPercentage / 100.0)
        
        # 기존 polygon 영역 내 포인트 체크 (최적화) - 새 형식 지원
        existing_shapes = input_data.get_existing_shapes()
        if existing_shapes and input_data.points:
            polygon_check = check_points_in_existing_polygons(input_data.points, existing_shapes)
            
            #=== UPDATE 20250826 Auto_labeling_v0.001 commit ===
            # 모든 포인트가 기존 polygon 내에 있으면 inference 스킵 
            if polygon_check["points_in_polygons"] and len(polygon_check["covered_points"]) == len(input_data.points):
                logger.info(f"All {len(input_data.points)} points are within existing polygons: {polygon_check['containing_polygons']}. Skipping inference.")
                
                # 빈 응답 반환
                processing_times = {
                    "total_duration_ms": 0,
                    "inference_ms": 0,
                    "post_processing_ms": 0
                }
                
                return SAM2ShapesResponse(
                    imageId=input_data.imageId,
                    imageUrl=image_url,
                    shapes=[],
                    marks=[],
                    imageWidth=output_width,
                    imageHeight=output_height,
                    processing_times=processing_times,
                    total_detections=0
                )
            
            # 일부 포인트만 기존 polygon 내에 있는 경우 경고 로그
            elif polygon_check["points_in_polygons"]:
                logger.info(f"{len(polygon_check['covered_points'])}/{len(input_data.points)} points are within existing polygons: {polygon_check['containing_polygons']}. Proceeding with inference for remaining points.")
        
        # 프롬프트 준비 및 예측 수행
        predictor = get_sam2_predictor()
        point_coords, point_labels, box = predictor.prepare_prompts(
            input_data.points, input_data.boxes, input_data.bbox
        )
        
        masks, iou_predictions = predictor.predict(image, point_coords, point_labels, box)
        
        # 최적 마스크 선택 모드: 포인트 프롬프트만 있고 박스가 없는 경우
        # SAM2는 항상 3개의 후보 마스크를 반환하므로 최고 IoU 마스크 선택
        optimal_mask_mode = (
            point_coords is not None and box is None
        )
        
        # 단일 컨투어 모드: 포인트 프롬프트 사용시 가장 큰 컨투어만 반환
        # 단일 점과 다중 점 모두 적용 (SAM2 마스크 내 여러 연결되지 않은 영역 처리)
        single_contour_mode = (
            point_coords is not None and box is None
        )
        
        # 최적 마스크 선택
        if len(masks) > 1:
            best_idx = int(iou_predictions.argmax())
            selected_mask = masks[best_idx]
            selected_iou = iou_predictions[best_idx]
            logger.info(f"Selected mask {best_idx} with IoU {selected_iou:.3f}")
        else:
            selected_mask = masks[0] if masks else None
            selected_iou = iou_predictions[0] if iou_predictions.size > 0 else 0.0
        
        if selected_mask is None:
            logger.warning("No mask generated from SAM2")
            return _create_empty_response(input_data, image_url, output_width, output_height, time.time() - start_time)
        
        # 마스크를 numpy 배열로 변환
        if hasattr(selected_mask, 'cpu'):
            new_mask = selected_mask.cpu().numpy().astype('uint8')
        else:
            new_mask = selected_mask.astype('uint8')
        
        # 새로운 마스크와 기존 polygon을 병합하여 경계를 공유하는 새로운 마스크 생성
        merged_mask, shared_boundary_polygons = merge_masks_with_shared_boundary(
            new_mask * 255,  # 0-255 스케일로 변환
            existing_shapes,
            image_width,
            image_height
        )
        
        # 결과를 detection 형태로 변환
        detections = []
        
        # 기존 polygon들과 경계를 공유하는 새로운 polygon들
        for polygon in shared_boundary_polygons:
            # 최소 면적 체크
            if polygon["mask_area"] >= min_mask_area_pixels:
                # 클래스 이름과 IoU 설정
                if input_data.classes:
                    polygon["class_name"] = input_data.classes[0]
                polygon["predicted_iou"] = float(selected_iou)
                polygon["confidence"] = float(selected_iou)
                detections.append(polygon)
        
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
        # Request JSON 로깅
        logger.info("=== SAM2 Avoid Polygons Request ===")
        logger.info(f"Request JSON: {json.dumps(request.model_dump(), indent=2, ensure_ascii=False)}")
        logger.info("======================================")
        print("=== SAM2 Avoid Polygons Request ===")
        print(f"Request JSON: {json.dumps(request.model_dump(), indent=2, ensure_ascii=False)}")
        print("======================================")
        
        logger.info(f"Received SAM2 avoid-polygons request: {request.dict()}")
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
        min_mask_area_pixels = 1024 #(image_height * image_width) * (request.min_mask_area_percentage / 100.0)
        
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
        print(mask_results)
        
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
    """SAM2 추론 - 레이어 방식으로 업데이트 (v3.01)"""
    # Request JSON 로깅 (redirect to layered)
    logger.info("=== SAM2 Inference Compatibility Request (→ Layered) ===")
    request_dict = input_data.model_dump()
    if 'image' in request_dict and request_dict['image']:
        request_dict['image'] = f"[base64 data: {len(request_dict['image'])} chars]"
    logger.info(f"Request JSON: {json.dumps(request_dict, indent=2, ensure_ascii=False)}")
    logger.info("============================================================")
    print("=== SAM2 Inference Compatibility Request (→ Layered) ===")
    print(f"Request JSON: {json.dumps(request_dict, indent=2, ensure_ascii=False)}")
    print("============================================================")
    
    logger.info(f"Received SAM2 request (using layered processing): {input_data.dict(exclude={'image'})}")
    return await sam2_layered_inference(input_data)


@router.get("/cache/stats")
async def get_cache_stats():
    """이미지 캐시 통계 정보 반환"""
    # Request 로깅
    logger.info("=== Cache Stats Request ===")
    logger.info("Request: GET /api/v3/cache/stats (no body)")
    logger.info("===============================")
    print("=== Cache Stats Request ===")
    print("Request: GET /api/v3/cache/stats (no body)")
    print("===============================")
    
    return image_cache.get_stats()


@router.delete("/cache/clear")
async def clear_cache():
    """캐시 전체 삭제"""
    try:
        # Request 로깅
        logger.info("=== Cache Clear Request ===")
        logger.info("Request: DELETE /api/v3/cache/clear (no body)")
        logger.info("===============================")
        print("=== Cache Clear Request ===")
        print("Request: DELETE /api/v3/cache/clear (no body)")
        print("===============================")
        
        image_cache.clear_cache()
        logger.info("Cache cleared successfully")
        return {"message": "Cache cleared successfully"}
    except Exception as e:
        logger.error(f"Failed to clear cache: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")


@router.get("/health")
async def health_check():
    """SAM2 API 헬스체크"""
    # Request 로깅
    logger.info("=== Health Check Request ===")
    logger.info("Request: GET /api/v3/health (no body)")
    logger.info("================================")
    print("=== Health Check Request ===")
    print("Request: GET /api/v3/health (no body)")
    print("================================")
    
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


def _process_masks_to_detections(masks, iou_predictions, classes, min_mask_area_pixels, image_shape, optimal_mask_mode=False, single_contour_mode=False, point_coords=None):
    """마스크를 detection 결과로 변환"""
    detections = []
    
    # 최적 마스크 선택: 포인트 프롬프트 사용시 최고 IoU 마스크만 선택
    # SAM2는 multimask_output=True로 항상 3개 후보를 반환하므로 최적 선택 필요
    if optimal_mask_mode and len(masks) > 1:
        best_idx = int(iou_predictions.argmax())
        masks_to_process = [masks[best_idx]]
        iou_preds_to_process = [iou_predictions[best_idx]]
        logger.info(f"Optimal mask selection: chose mask {best_idx} with IoU {iou_predictions[best_idx]:.3f} from {len(masks)} candidates")
    else:
        masks_to_process = masks
        iou_preds_to_process = iou_predictions
    
    for idx, (mask, iou_pred) in enumerate(zip(masks_to_process, iou_preds_to_process)):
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
        
        # 마스크 처리 및 분리 (단일 컨투어 모드시 포인트와 가장 가까운 큰 컨투어 선택)
        processed_segments = process_separated_masks(
            det_info, mask_np, min_mask_area_pixels, image_shape, single_contour_mode,
            point_coords.tolist() if point_coords is not None else None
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


def _create_empty_response(input_data, image_url, width, height, elapsed_time):
    """빈 응답 생성"""
    processing_times = {
        "total_duration_ms": elapsed_time * 1000,
        "inference_ms": 0,
        "post_processing_ms": 0
    }
    
    return SAM2ShapesResponse(
        imageId=input_data.imageId,
        imageUrl=image_url,
        shapes=[],
        marks=[],
        imageWidth=width,
        imageHeight=height,
        processing_times=processing_times,
        total_detections=0
    )


def _simplify_contour(contour: np.ndarray, 
                     approx_epsilon: float = 0.0005,
                     quality: Optional[str] = None) -> List[List[float]]:
    """
    컨투어 단순화 - 품질 기반 적응형 단순화
    
    Args:
        contour: 입력 컨투어
        approx_epsilon: epsilon 값 (legacy 파라미터)
        quality: 단순화 품질 레벨 ("low", "medium", "high", "ultra")
    
    Returns:
        단순화된 polygon 좌표 리스트
    """
    try:
        # 품질 레벨 결정 (기본값: high)
        if quality is None:
            # 컨투어 크기에 따라 자동 품질 결정
            points_count = len(contour)
            if points_count < 50:
                quality = "ultra"  # 작은 객체는 디테일 보존
            elif points_count < 200:
                quality = "high"
            elif points_count < 500:
                quality = "medium"
            else:
                quality = "low"  # 매우 큰 객체는 더 단순화
            
            logger.debug(f"Auto-selected quality '{quality}' for {points_count} points")
        
        # 개선된 단순화 함수 사용
        return simplify_contour_refined(contour, approx_epsilon, quality)
        
    except ImportError:
        # Fallback: 기존 방식 사용
        #logger.warning("Advanced simplification module not available, using legacy method")
        try:
            perimeter = cv2.arcLength(contour, True)
            epsilon = max(0.0001, approx_epsilon) * perimeter
            simplified_contour = cv2.approxPolyDP(contour, epsilon, True)
            
            # 단순화 후에도 최소 점 개수 확인
            if len(simplified_contour) < 3:
                simplified_contour = contour
            
            # 컨투어를 리스트로 변환
            if simplified_contour.ndim == 3 and simplified_contour.shape[2] == 2:
                polygon_points = simplified_contour.squeeze().tolist()
            else:
                polygon_points = simplified_contour.tolist()
            
            # 빈 리스트 또는 잘못된 형태 체크
            if not polygon_points or len(polygon_points) < 3:
                return []
            
            return polygon_points
            
        except Exception as e:
            logger.warning(f"Failed to convert contour to list: {e}")
            return []


@router.post("/sam/inference/layered", response_model=SAM2ShapesResponse)
async def sam2_layered_inference(input_data: SAM2ShapesRequest):
    """
    SAM2 레이어 방식 inference
    
    새로운 접근 방식:
    1. 기존 segment masks → A mask (동일 색상 255)
    2. 새로운 SAM2 mask → B mask (다른 색상 128)
    3. B mask 위에 A mask 겹치기 (A가 우선순위)
    4. 조정된 SAM2 polygon 생성 (A의 경계 좌표 활용)
    """
    start_time = time.time()
    
    try:
        # Request JSON 로깅 - 실제 들어오는 형식 확인
        logger.info("=== SAM2 Layered Inference Request ===")
        request_dict = input_data.model_dump()
        # 이미지 데이터는 너무 길어서 제외
        if 'image' in request_dict and request_dict['image']:
            request_dict['image'] = f"[base64 data: {len(request_dict['image'])} chars]"
        #logger.info(f"Request JSON: {json.dumps(request_dict, indent=2, ensure_ascii=False)}")
        #logger.info("==========================================")
        # print("=== SAM2 Layered Inference Request ===")
        # print(f"Request JSON: {json.dumps(request_dict, indent=2, ensure_ascii=False)}")
        # print("==========================================")
        
        logger.info(f"SAM2 layered inference started for image: {input_data.imageUrl}")
        
        # 이미지 로드 및 검증
        image, image_url = _load_image_from_request(input_data)
        image_height, image_width, output_height, output_width = validate_image_dimensions(
            image, input_data.imageWidth, input_data.imageHeight
        )
        
        
        # 기본 파라미터 설정
        min_mask_area_percentage = input_data.minMaskAreaPercentage or 0.05
        min_mask_area_pixels = 1024 #(image_width * image_height * min_mask_area_percentage) / 100
        
        logger.debug(f"Image dimensions: {image_width}x{image_height}")
        logger.debug(f"Min area: {min_mask_area_pixels} pixels ({min_mask_area_percentage}%)")
        
        # 기존 polygon 영역 내 포인트 체크 (최적화) - 새 형식 지원
        existing_shapes = input_data.get_existing_shapes()
        if existing_shapes and input_data.points:
            polygon_check = check_points_in_existing_polygons(input_data.points, existing_shapes)
            
            #=== UPDATE 20250826 Auto_labeling_v0.001 commit ===
            # 모든 포인트가 기존 polygon 내에 있으면 inference 스킵 
            if polygon_check["points_in_polygons"] and len(polygon_check["covered_points"]) == len(input_data.points):
                logger.info(f"All {len(input_data.points)} points are within existing polygons: {polygon_check['containing_polygons']}. Skipping inference.")
                
                # 빈 응답 반환
                processing_times = {
                    "total_duration_ms": (time.time() - start_time) * 1000,
                    "inference_ms": 0,
                    "post_processing_ms": 0
                }
                
                return SAM2ShapesResponse(
                    imageId=input_data.imageId,
                    imageUrl=image_url,
                    shapes=[],
                    marks=[],
                    imageWidth=output_width,
                    imageHeight=output_height,
                    processing_times=processing_times,
                    total_detections=0
                )
            
            # 일부 포인트만 기존 polygon 내에 있는 경우 경고 로그
            elif polygon_check["points_in_polygons"]:
                logger.info(f"{len(polygon_check['covered_points'])}/{len(input_data.points)} points are within existing polygons: {polygon_check['containing_polygons']}. Proceeding with inference for remaining points.")
        
        # SAM2 예측 수행
        predictor = get_sam2_predictor()
        point_coords, point_labels, box = predictor.prepare_prompts(
            input_data.points, input_data.boxes, input_data.bbox
        )
        
        masks, iou_predictions = predictor.predict(image, point_coords, point_labels, box)
        
        logger.info(f"SAM2 returned {len(masks) if masks is not None else 0} candidate masks")
        
        if masks is None or (isinstance(masks, np.ndarray) and masks.size == 0) or (isinstance(masks, list) and len(masks) == 0):
            logger.warning("No prediction result from SAM2")
            return _create_empty_response(input_data, image_url, output_width, output_height, time.time() - start_time)
        
        # process_separated_masks를 사용하여 input points를 모두 포함하는 최적 마스크 선택
        selected_mask = None
        selected_iou = 0.0
        
        if point_coords is not None and len(point_coords) > 0:
            # 포인트 기반 마스크 선택: 모든 포인트를 포함하는 마스크 찾기
            points_list = point_coords.tolist() if hasattr(point_coords, 'tolist') else point_coords
            
            for idx, (mask, iou) in enumerate(zip(masks, iou_predictions)):
                # 마스크를 numpy 배열로 변환
                if hasattr(mask, 'cpu'):
                    mask_np = mask.cpu().numpy().astype('uint8')
                else:
                    mask_np = mask.astype('uint8')
                #debug mask    
                #cv2.imwrite(f"/app/debug/sam2_layered_mask_{idx}.png", mask_np * 255)

                # 컨투어 찾기
                contours, _ = cv2.findContours(mask_np * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                # 모든 포인트를 포함하는 컨투어가 있는지 확인
                for contour in contours:
                    contains_all_points = True
                    for point in points_list:
                        pt = (float(point[0]), float(point[1]))
                        if cv2.pointPolygonTest(contour, pt, False) < 0:
                            contains_all_points = False
                            break
                    
                    if contains_all_points:
                        # 모든 포인트를 포함하는 컨투어를 가진 마스크 발견
                        area = cv2.contourArea(contour)
                        logger.info(f"Mask {idx} contains all {len(points_list)} points (area: {area:.1f}, IoU: {iou:.3f})")
                        
                        # IoU가 더 높거나 첫 번째 적합한 마스크인 경우 선택
                        if selected_mask is None or iou > selected_iou:
                            selected_mask = mask
                            selected_iou = iou
                            break  # 이 마스크에서 더 이상 컨투어 체크 불필요
            
            if selected_mask is None:
                logger.warning(f"No mask contains all {len(points_list)} input points, falling back to highest IoU")
                # 폴백: 모든 포인트를 포함하는 마스크가 없으면 IoU 기반 선택
                best_idx = int(iou_predictions.argmax())
                selected_mask = masks[best_idx]
                selected_iou = iou_predictions[best_idx]
                logger.info(f"Fallback: Selected mask {best_idx} with highest IoU: {selected_iou:.3f}")
        else:
            # 포인트가 없는 경우 기존 방식: 최고 IoU 마스크 선택
            if len(masks) > 1:
                best_idx = int(iou_predictions.argmax())
                selected_mask = masks[best_idx]
                selected_iou = iou_predictions[best_idx]
                logger.info(f"No points provided, selected mask {best_idx} with IoU: {selected_iou:.3f}")
            else:
                selected_mask = masks[0]
                selected_iou = iou_predictions[0] if iou_predictions.size > 0 else 0.0
                logger.info(f"Selected single mask with IoU: {selected_iou:.3f}")
        
        if selected_mask is None:
            logger.warning("No mask generated from SAM2")
            return _create_empty_response(input_data, image_url, output_width, output_height, time.time() - start_time)
        
        # 마스크를 numpy 배열로 변환
        if hasattr(selected_mask, 'cpu'):
            sam2_mask = selected_mask.cpu().numpy().astype('uint8')
        else:
            sam2_mask = selected_mask.astype('uint8')
        
        # 새로운 레이어 방식으로 처리 (point_coords 전달하여 단일 polygon 선택)
        points_list = point_coords.tolist() if point_coords is not None and hasattr(point_coords, 'tolist') else point_coords
        layered_result = process_layered_masks_v301(
            sam2_mask,  # 원본 마스크
            existing_shapes,  # 새 형식에서 추출한 기존 shapes
            image_width,
            image_height,
            points_list  # 포인트 좌표 전달
        )
        
        # 결과를 detection 형태로 변환
        detections = []
        
        logger.info(f"Layered result contains {len(layered_result['adjusted_polygons'])} polygon(s)")
        
        # 조정된 SAM2 polygon들을 detection으로 변환
        for polygon in layered_result["adjusted_polygons"]:
            # 최소 면적 체크
            if polygon["mask_area"] >= min_mask_area_pixels:
                # 클래스 이름과 IoU 설정
                if input_data.classes:
                    polygon["class_name"] = input_data.classes[0]
                
                # detection 형태로 변환
                detection = {
                    "class_name": polygon["class_name"],
                    "confidence": float(selected_iou),
                    "bbox": polygon["bbox"],
                    "mask_polygon": polygon["mask_polygon"],
                    "mask_area": polygon["mask_area"],
                    "mask_perimeter": polygon["mask_perimeter"],
                    "contour_id": polygon["contour_id"],
                    "predicted_iou": float(selected_iou),
                    "source": "layered_processing",
                    "processing_method": "layered_overlay",
                    "uses_existing_boundaries": polygon.get("uses_existing_boundaries", True),
                    "adjustment_ratio": polygon.get("adjustment_ratio", 1.0)
                }
                detections.append(detection)
        
        # 응답 생성
        inference_time = time.time() - start_time
        response = _create_shapes_response(
            detections, output_width, output_height, input_data.imageId, 
            image_url, inference_time, len(detections)
        )
        
        # 레이어 처리 통계를 응답에 추가
        response_dict = response.dict() if hasattr(response, 'dict') else response
        if "processing_stats" not in response_dict:
            response_dict["processing_stats"] = {}
        response_dict["processing_stats"].update(layered_result["processing_stats"])
        
        # 디버깅 정보 추가  
        response_dict["debug_info"] = {
            "processing_method": layered_result["layer_info"]["method"],
            "a_mask_pixels": layered_result["processing_stats"]["a_mask_pixels"],
            "b_mask_pixels": layered_result["processing_stats"]["b_mask_pixels"], 
            "b_visible_pixels": layered_result["processing_stats"]["b_visible_pixels"],
            "overlap_pixels": layered_result["processing_stats"]["overlap_pixels"],
            "b_visibility_ratio": layered_result["processing_stats"]["b_visibility_ratio"],
            "existing_polygons_count": layered_result["processing_stats"]["existing_polygons_count"],
            "adjusted_polygons_count": layered_result["processing_stats"]["adjusted_polygons_count"],
            "processing_time_ms": layered_result["processing_stats"]["processing_time_ms"]
        }
        
        logger.info(f"SAM2 layered inference completed: {len(detections)} detection(s) in {inference_time:.3f}s")
        
        # 최종 검증
        if len(detections) > 1:
            logger.warning(f"WARNING: Multiple detections ({len(detections)}) being returned when only 1 expected!")
            logger.warning(f"Detection areas: {[d['mask_area'] for d in detections]}")
            
            # 강제로 가장 큰 detection만 반환
            largest_detection = max(detections, key=lambda d: d['mask_area'])
            detections = [largest_detection]
            response_dict["shapes"] = convert_sam2_to_shapes(
                detections=[largest_detection],
                image_width=output_width,
                image_height=output_height,
                image_id=input_data.imageId,
                image_url=image_url
            )["shapes"]
            logger.info(f"Forced single detection with area: {largest_detection['mask_area']}")
        
        return response_dict
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"SAM2 layered inference error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"SAM2 layered inference failed: {str(e)}")