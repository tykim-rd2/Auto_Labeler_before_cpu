"""
Mask processing and polygon extraction utilities
"""
import cv2
import numpy as np
import time
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


def process_separated_masks(det: Dict[str, Any], non_overlapping_mask: np.ndarray, 
                          min_mask_area_pixels: float, image_shape: tuple, 
                          use_largest_contour_only: bool = False) -> List[Dict[str, Any]]:
    """분리된 마스크를 개별적으로 처리"""
    # 모폴로지 연산으로 노이즈 제거
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned_mask = cv2.morphologyEx(non_overlapping_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # 컨투어 찾기
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    separated_detections = []
    
    # 단일 컨투어 모드: 포인트 입력 시 가장 큰 컨투어만 사용
    if use_largest_contour_only and contours:
        # 가장 큰 컨투어 선택
        largest_contour = max(contours, key=cv2.contourArea)
        contours_to_process = [largest_contour]
        logger.info(f"Single contour mode: using largest contour only (area={cv2.contourArea(largest_contour):.1f}) from {len(contours)} contours")
    else:
        contours_to_process = contours
    
    # 각 컨투어 처리
    for idx, contour in enumerate(contours_to_process):
        area = cv2.contourArea(contour)
        
        # 면적 및 형태 유효성 검사
        if not _is_valid_contour(contour, area, min_mask_area_pixels):
            continue
        
        # 컨투어 단순화 및 변환
        polygon_points = _simplify_contour(contour)
        if not polygon_points or len(polygon_points) < 3:
            continue
        
        # 바운딩 박스 계산
        x, y, w, h = cv2.boundingRect(contour)
        if w < 5 or h < 5:
            continue
        
        # 고유 ID 생성
        contour_id = f"sam2_seg{idx}_{int(area)}_{int(time.time()*1000)%10000}"
        
        # 형태 복잡도 계산
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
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
        
        logger.debug(f"Processed separated mask: {contour_id}, area={area:.1f}, points={len(polygon_points)}")
    
    return separated_detections


def _is_valid_contour(contour: np.ndarray, area: float, min_area: float) -> bool:
    """컨투어 유효성 검사"""
    if contour.shape[0] < 3 or area < min_area:
        return False
    
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return False
    
    # 형태 복잡도 체크 (circularity ratio)
    circularity = 4 * np.pi * area / (perimeter * perimeter)
    if circularity < 0.005:  # 너무 복잡한 형태는 제외
        return False
    
    return True

def _simplify_contour(contour: np.ndarray, approx_epsilon: float = 0.0005) -> List[List[float]]:
    """컨투어 단순화"""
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


def create_exclusion_mask(existing_shapes: List[Any], image_width: int, image_height: int) -> np.ndarray:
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
    return mask & exclusion_mask