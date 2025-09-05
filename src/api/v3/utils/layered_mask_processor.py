#!/usr/bin/env python3
"""
Layered Mask Processing System for v3.01
기존 마스크 우선순위 기반의 새로운 마스크 통합 시스템

처리 과정:
1. 기존 segment masks → A mask (동일 색상 255)
2. 새로운 SAM2 mask → B mask (다른 색상 128)  
3. B mask 위에 A mask 겹치기 (A가 B 일부 가림)
4. 가려진 B mask의 새로운 polygon 생성 (A의 좌표 활용)
"""

import cv2
import numpy as np
import time
import logging
from typing import List, Dict, Any, Tuple, Optional

logger = logging.getLogger(__name__)

def process_layered_masks_v301(sam2_mask: np.ndarray, existing_shapes: List[Any],
                              image_width: int, image_height: int,
                              point_coords: List[List[float]] = None) -> Dict[str, Any]:
    """
    v3.01용 레이어 기반 마스크 처리 (최적화된 버전)
    
    Args:
        sam2_mask: SAM2 inference 결과 마스크
        existing_shapes: 기존 polygon shapes
        image_width: 이미지 너비
        image_height: 이미지 높이
        
    Returns:
        결과 딕셔너리:
        {
            "adjusted_polygons": List[Dict],   # 조정된 SAM2 polygon들
            "processing_stats": Dict,          # 처리 통계
            "layer_info": Dict                 # 레이어 정보
        }
    """
    start_time = time.time()
    
    logger.info("Starting v3.01 layered mask processing")
    
    # 1단계: A mask 생성 (기존 segments - 모두 동일 색상)
    a_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    existing_polygons_info = []
    
    logger.debug(f"Processing {len(existing_shapes)} existing shapes for A mask")
    
    for idx, shape in enumerate(existing_shapes):
        if shape.type != "polygon" or not shape.points:
            continue
        
        # polygon 포인트 변환
        polygon_points = []
        for point in shape.points:
            x = int(np.clip(getattr(point, 'x', 0), 0, image_width - 1))
            y = int(np.clip(getattr(point, 'y', 0), 0, image_height - 1))
            polygon_points.append([x, y])
        
        if len(polygon_points) >= 3:
            # 모든 기존 polygon을 동일한 값(255)으로 A mask에 그리기
            polygon_array = np.array(polygon_points, dtype=np.int32)
            cv2.fillPoly(a_mask, [polygon_array], 255)
            
            # 메타데이터 저장
            existing_polygons_info.append({
                "polygon_points": polygon_points,
                "class_name": getattr(shape, 'className', 'existing'),
                "shape_id": getattr(shape, 'id', f"existing_{idx}")
            })
            
            logger.debug(f"Added existing polygon {idx}: {len(polygon_points)} points")
    
    # 2단계: B mask 생성 (SAM2 - 다른 색상)
    if sam2_mask.shape != (image_height, image_width):
        logger.debug(f"Resizing SAM2 mask from {sam2_mask.shape} to ({image_height}, {image_width})")
        sam2_mask = cv2.resize(
            sam2_mask, 
            (image_width, image_height), 
            interpolation=cv2.INTER_NEAREST
        )
    
    b_mask = np.where(sam2_mask > 0, 128, 0).astype(np.uint8)
    b_mask_pixels = int(np.sum(b_mask > 0))
    logger.debug(f"B mask created with {b_mask_pixels} pixels")
    
    # 3단계: B 위에 A 겹치기 (A 우선순위)
    layered_mask = b_mask.copy()
    layered_mask[a_mask > 0] = 255  # A가 B를 가림
    
    a_pixels = int(np.sum(a_mask > 0))
    b_visible = int(np.sum(layered_mask == 128))
    overlap = b_mask_pixels - b_visible
    
    logger.debug(f"Layered mask: A={a_pixels}px, B_original={b_mask_pixels}px, B_visible={b_visible}px, overlap={overlap}px")
    
    # 4단계: 조정된 SAM2 polygon 생성 (단일 polygon만 반환)
    adjusted_polygons = _extract_adjusted_polygons_v301(
        layered_mask, existing_polygons_info, point_coords
    )
    
    # 통계 계산
    processing_time = time.time() - start_time
    a_pixels = int(np.sum(a_mask > 0))
    b_pixels = int(np.sum(b_mask > 0))
    b_visible = int(np.sum(layered_mask == 128))
    overlap = b_pixels - b_visible
    
    stats = {
        "processing_time_ms": processing_time * 1000,
        "existing_polygons_count": len(existing_polygons_info),
        "adjusted_polygons_count": len(adjusted_polygons),
        "a_mask_pixels": a_pixels,
        "b_mask_pixels": b_pixels,
        "b_visible_pixels": b_visible,
        "overlap_pixels": overlap,
        "b_visibility_ratio": b_visible / b_pixels if b_pixels > 0 else 0
    }
    
    layer_info = {
        "method": "layered_overlay_v301",
        "a_priority": True,
        "boundary_adjustment": True,
        "void_elimination": True
    }
    
    logger.info(f"v3.01 layered processing complete in {processing_time*1000:.2f}ms")
    logger.info(f"Result: {len(adjusted_polygons)} adjusted polygons, {b_visible/b_pixels*100:.1f}% B visibility")
    
    return {
        "adjusted_polygons": adjusted_polygons,
        "processing_stats": stats,
        "layer_info": layer_info
    }

def _extract_adjusted_polygons_v301(layered_mask: np.ndarray, 
                                   existing_polygons_info: List[Dict],
                                   point_coords: List[List[float]] = None) -> List[Dict]:
    """v3.01용 조정된 polygon 추출 - 단일 최적 polygon만 반환"""
    
    # B mask의 가시 영역만 추출 (값이 128인 부분)
    b_visible_mask = np.where(layered_mask == 128, 255, 0).astype(np.uint8)
    
    b_visible_pixels = np.sum(b_visible_mask > 0)
    logger.debug(f"B visible mask pixels: {b_visible_pixels}")
    
    if b_visible_pixels == 0:
        logger.info("No visible B mask area found")
        return []
    
    # 가시 영역에서 contour 찾기
    contours, _ = cv2.findContours(b_visible_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    logger.debug(f"Found {len(contours)} contours in visible B mask")
    
    if not contours:
        return []
    
    # 적응형 최소 컨투어 면적 계산
    mask_height, mask_width = layered_mask.shape
    total_pixels = mask_height * mask_width
    
    if total_pixels > 2000000:  # 고해상도
        min_contour_area = 50
    elif total_pixels > 500000:  # 중해상도
        min_contour_area = 25
    else:  # 저해상도
        min_contour_area = 10
    
    logger.debug(f"Using adaptive min_contour_area: {min_contour_area} pixels for {total_pixels:,} total pixels")
    
    # 포인트가 제공된 경우: 모든 포인트를 포함하는 가장 큰 contour 선택
    selected_contour = None
    
    if point_coords and len(point_coords) > 0:
        # 모든 포인트를 포함하는 contour 찾기
        valid_contours = []
        for idx, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            logger.debug(f"Contour {idx}: area={area:.1f}, min_required={min_contour_area}")
            
            if area < min_contour_area:  # 적응형 최소값 사용
                logger.debug(f"Contour {idx} skipped: area {area:.1f} < min {min_contour_area}")
                continue
                
            contains_all = True
            for point in point_coords:
                pt = (float(point[0]), float(point[1]))
                if cv2.pointPolygonTest(contour, pt, False) < 0:
                    contains_all = False
                    break
            
            if contains_all:
                valid_contours.append((contour, area))
                logger.debug(f"Contour {idx} contains all {len(point_coords)} points (area: {area:.1f})")
        
        # 가장 큰 valid contour 선택
        if valid_contours:
            selected_contour = max(valid_contours, key=lambda x: x[1])[0]
            selected_area = max(valid_contours, key=lambda x: x[1])[1]
            logger.info(f"Selected contour containing all {len(point_coords)} points (area: {selected_area:.1f})")
    
    # 포인트가 없거나 valid contour가 없는 경우: 가장 큰 contour 선택
    if selected_contour is None:
        # 최소 면적을 만족하는 컨투어 중에서 가장 큰 것 선택
        large_contours = [(c, cv2.contourArea(c)) for c in contours if cv2.contourArea(c) >= min_contour_area]
        
        if large_contours:
            selected_contour = max(large_contours, key=lambda x: x[1])[0]
            selected_area = max(large_contours, key=lambda x: x[1])[1]
            logger.info(f"Selected largest valid contour (area: {selected_area:.1f})")
        else:
            # 모든 컨투어가 너무 작은 경우, 가장 큰 것이라도 선택
            selected_contour = max(contours, key=cv2.contourArea)
            selected_area = cv2.contourArea(selected_contour)
            logger.warning(f"All contours below min_area, selected largest anyway (area: {selected_area:.1f})")
    
    # 선택된 단일 contour 처리
    area = cv2.contourArea(selected_contour)
    if area < min_contour_area:  # 적응형 최소값 사용
        logger.warning(f"Selected contour area too small: {area:.1f} < {min_contour_area}")
        return []
    
    # 기본 contour에서 polygon 추출
    original_polygon = _contour_to_polygon_v301(selected_contour)
    
    # A mask의 경계 좌표를 활용하여 polygon 조정
    adjusted_polygon = _adjust_polygon_with_existing_boundaries_v301(
        original_polygon, existing_polygons_info
    )
    
    # 조정된 polygon 정보 생성
    if len(adjusted_polygon) >= 3:
        polygon_array = np.array(adjusted_polygon, dtype=np.int32)
        adjusted_area = cv2.contourArea(polygon_array)
        perimeter = cv2.arcLength(polygon_array, True)
        x, y, w, h = cv2.boundingRect(polygon_array)
        
        # 단일 polygon 반환 (리스트에 하나만)
        adjusted_polygon_info = {
            "class_name": "adjusted_sam2_segment",
            "confidence": 0.95,
            "mask_polygon": adjusted_polygon,
            "mask_area": adjusted_area,
            "mask_perimeter": perimeter,
            "bbox": [x, y, x + w, y + h],
            "source": "layered_processing_v301",
            "contour_id": f"layered_v301_single_{int(adjusted_area)}_{int(time.time()*1000)%10000}",
            "original_area": area,
            "adjustment_ratio": adjusted_area / area if area > 0 else 0,
            "uses_existing_boundaries": True,
            "processing_method": "layered_overlay",
            "is_single_selection": True  # 단일 선택 표시
        }
        
        logger.info(f"✅ Created SINGLE adjusted polygon: area {adjusted_area:.1f} "
                   f"(original: {area:.1f}, ratio: {adjusted_polygon_info['adjustment_ratio']:.2f})")
        
        return [adjusted_polygon_info]  # 단일 polygon만 반환
    else:
        logger.warning(f"❌ Adjusted polygon invalid: only {len(adjusted_polygon)} points")
    
    return []

def _contour_to_polygon_v301(contour: np.ndarray) -> List[List[int]]:
    """Contour를 polygon 좌표 리스트로 변환 (v3.01 최적화)"""
    # Contour 단순화
    perimeter = cv2.arcLength(contour, True)
    epsilon = 0.002 * perimeter  # 단순화 정도
    simplified_contour = cv2.approxPolyDP(contour, epsilon, True)
    
    # 좌표 변환
    if simplified_contour.ndim == 3 and simplified_contour.shape[2] == 2:
        polygon = simplified_contour.squeeze().tolist()
    else:
        polygon = simplified_contour.reshape(-1, 2).tolist()
    
    # int 변환 및 유효성 검사
    polygon = [[int(p[0]), int(p[1])] for p in polygon if len(p) >= 2]
    
    return polygon

def _adjust_polygon_with_existing_boundaries_v301(original_polygon: List[List[int]], 
                                                 existing_polygons_info: List[Dict]) -> List[List[int]]:
    """
    기존 polygon의 경계 좌표를 활용하여 새 polygon 조정 (v3.01 최적화)
    
    Args:
        original_polygon: 원본 SAM2 polygon 좌표
        existing_polygons_info: 기존 polygon들의 정보
        
    Returns:
        adjusted_polygon: 조정된 polygon 좌표
    """
    if not existing_polygons_info:
        return original_polygon
    
    adjusted_polygon = []
    
    # 각 점에 대해 가장 가까운 A mask 경계점으로 조정
    for point in original_polygon:
        x, y = point
        
        # 현재 점에서 가장 가까운 A mask 경계점 찾기
        min_distance = float('inf')
        best_point = [x, y]
        
        for polygon_info in existing_polygons_info:
            polygon_points = polygon_info['polygon_points']
            
            for existing_point in polygon_points:
                px, py = existing_point
                distance = (x - px)**2 + (y - py)**2
                
                if distance < min_distance:
                    min_distance = distance
                    best_point = [px, py]
        
        # 임계값(8픽셀) 내에 있으면 A 좌표 사용, 아니면 원본 사용
        if np.sqrt(min_distance) <= 8:
            adjusted_polygon.append(best_point)
        else:
            adjusted_polygon.append([x, y])
    
    return adjusted_polygon

# 편의 함수들
def quick_layered_processing(existing_polygons: List[List[Tuple[int, int]]], 
                            sam2_polygon: List[Tuple[int, int]], 
                            image_size: Tuple[int, int] = (640, 480)) -> Dict:
    """
    빠른 레이어 처리 (테스트용)
    
    Args:
        existing_polygons: 기존 polygon 좌표들 [[(x1,y1), (x2,y2), ...], ...]
        sam2_polygon: SAM2 polygon 좌표 [(x1,y1), (x2,y2), ...]
        image_size: (width, height)
        
    Returns:
        처리 결과
    """
    width, height = image_size
    
    # Mock shape 객체 생성
    class MockPoint:
        def __init__(self, x, y):
            self.x = x
            self.y = y
    
    class MockShape:
        def __init__(self, points):
            self.type = "polygon"
            self.points = [MockPoint(p[0], p[1]) for p in points]
            self.className = "test"
            self.id = "test_shape"
    
    existing_shapes = [MockShape(poly) for poly in existing_polygons]
    
    # SAM2 마스크 생성
    sam2_mask = np.zeros((height, width), dtype=np.uint8)
    sam2_array = np.array(sam2_polygon, dtype=np.int32)
    cv2.fillPoly(sam2_mask, [sam2_array], 255)
    
    return process_layered_masks_v301(sam2_mask, existing_shapes, width, height)