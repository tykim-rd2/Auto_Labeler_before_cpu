"""
Mask processing and polygon extraction utilities
"""
import cv2
import numpy as np
import time
import json
import hashlib
from typing import List, Dict, Any, Tuple
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)

# 캐시 크기 설정
EXCLUSION_MASK_CACHE_SIZE = 100
_exclusion_mask_cache_hits = 0
_exclusion_mask_cache_misses = 0


def process_separated_masks(det: Dict[str, Any], non_overlapping_mask: np.ndarray, 
                          min_mask_area_pixels: float, image_shape: tuple, 
                          use_largest_contour_only: bool = False,
                          point_coords: List[List[float]] = None) -> List[Dict[str, Any]]:
    """분리된 마스크를 개별적으로 처리"""
    # 모폴로지 연산으로 노이즈 제거
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned_mask = cv2.morphologyEx(non_overlapping_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # 컨투어 찾기
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    separated_detections = []
    
    # 입력 포인트가 있는 경우, 모든 포인트를 포함하는 컨투어만 필터링
    if point_coords and len(point_coords) > 0:
        points_array = np.array(point_coords, dtype=np.int32)
        filtered_contours = []
        for contour in contours:
            contains_all_points = True
            for point in points_array:
                if cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) < 0:
                    contains_all_points = False
                    break
            if contains_all_points:
                filtered_contours.append(contour)
        contours = filtered_contours
        if len(contours) == 0:
            logger.warning("No contours contain all input points")
            return []
        logger.info(f"Filtered to {len(contours)} contours containing all {len(points_array)} points")
    
    # 단일 컨투어 모드: 포인트 입력 시 모든 포인트와 가장 가까운 큰 컨투어 선택
    if use_largest_contour_only and contours and point_coords and len(point_coords) > 0:
        points = np.array(point_coords)
        ## Auto_labeling_v0.001 commit
        # 각 컨투어에 대해 모든 포인트와의 거리와 면적을 고려한 점수 계산
        contour_scores = []
        for contour in contours:
            # 컨투어의 중심점 계산
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                center = np.array([cx, cy])
                
                # 모든 포인트와의 거리 계산
                distances = np.linalg.norm(points - center, axis=1)
                # 가장 가까운 포인트까지의 거리 사용
                min_distance = np.min(distances)
                # 평균 거리도 고려
                mean_distance = np.mean(distances)
                
                area = cv2.contourArea(contour)
                
                # 거리가 가까울수록, 면적이 클수록 높은 점수
                # 최소 거리와 평균 거리를 모두 고려 
                min_distance_weight = np.exp(-min_distance / 100.0)
                mean_distance_weight = np.exp(-mean_distance / 150.0)
                # 최소 거리에 더 큰 가중치 부여
                distance_weight = 0.7 * min_distance_weight + 0.3 * mean_distance_weight
                score = area * distance_weight
                
                contour_scores.append((score, contour, min_distance, mean_distance))
        
        if contour_scores:
            # 가장 높은 점수를 가진 컨투어 선택
            best_score, best_contour, min_dist, mean_dist = max(contour_scores, key=lambda x: x[0])
            contours_to_process = [best_contour]
            
            area = cv2.contourArea(best_contour)
            logger.info(f"Selected best contour: area={area:.1f}, min_distance={min_dist:.1f}, mean_distance={mean_dist:.1f} from {len(points)} points")
        else:
            contours_to_process = contours
    else:
        contours_to_process = contours
    
    # 각 컨투어 처리
    for idx, contour in enumerate(contours_to_process):
        area = cv2.contourArea(contour)
        
        # 면적 및 형태 유효성 검사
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
        #================= ISSUE CHECK ==========================
        #========= 2025-08-26 issue point out segment mask ======
        print("================= SAM2 RESPONSE ====================")
        print(detection_data)
        print("=====================================================")
        #========================================================
        separated_detections.append(detection_data)
        
        logger.debug(f"Processed separated mask: {contour_id}, area={area:.1f}, points={len(polygon_points)}")
    
    return separated_detections


def _is_valid_contour(contour: np.ndarray, area: float, min_area: float, points: List[List[float]] = None) -> bool:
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
    
    # 포인트가 주어진 경우, 컨투어가 최소 하나의 포인트를 포함하는지 확인
    if points is not None and len(points) > 0:
        points_array = np.array(points, dtype=np.int32)
        contains_point = False
        for point in points_array:
            if cv2.pointPolygonTest(contour, (float(point[0]), float(point[1])), False) >= 0:
                contains_point = True
                break
        if not contains_point:
            logger.debug(f"Contour does not contain any input points, area={area:.1f}")
            return False
    
    return True

def _simplify_contour(contour: np.ndarray, approx_epsilon: float = 0.0005) -> List[List[float]]:
    """컨투어 단순화 - 품질 기반 적응형 단순화 사용"""
    try:
        # 새로운 적응형 단순화 모듈 import
        from .contour_simplification import simplify_contour_refined
        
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
        
        return simplify_contour_refined(contour, approx_epsilon, quality)
        
    except ImportError:
        # Fallback: 기존 방식 사용
        logger.debug("Advanced simplification not available, using legacy method")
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


def _generate_shapes_hash(shapes: List[Any], image_width: int, image_height: int) -> str:
    """기존 shapes 리스트의 해시값 생성"""
    # shapes 데이터를 정규화된 문자열로 변환
    shapes_data = []
    for shape in shapes:
        if shape.type != "polygon" or not shape.points:
            continue
        points_data = []
        for point in shape.points:
            x = int(np.clip(getattr(point, 'x', 0), 0, image_width - 1))
            y = int(np.clip(getattr(point, 'y', 0), 0, image_height - 1))
            points_data.append([x, y])
        if points_data:
            shapes_data.append({
                'type': shape.type,
                'points': points_data,
                'class': getattr(shape, 'className', 'unknown')
            })
    
    # 정규화된 문자열로 변환하고 해시 생성
    shapes_str = json.dumps(shapes_data, sort_keys=True)
    return hashlib.sha256(f"{shapes_str}_{image_width}_{image_height}".encode()).hexdigest()


@lru_cache(maxsize=EXCLUSION_MASK_CACHE_SIZE)
def _get_cached_exclusion_mask(shapes_hash: str, image_width: int, image_height: int) -> np.ndarray:
    """해시값으로 캐시된 exclusion mask 반환"""
    global _exclusion_mask_cache_hits
    _exclusion_mask_cache_hits += 1
    return np.ones((image_height, image_width), dtype=np.uint8)


def create_exclusion_mask_cached(existing_shapes: List[Any], image_width: int, image_height: int) -> np.ndarray:
    """캐시를 사용하여 기존 polygon 영역들을 제외하는 마스크 생성"""
    global _exclusion_mask_cache_misses
    
    if not existing_shapes:
        return np.ones((image_height, image_width), dtype=np.uint8)
    
    # shapes의 해시값 생성
    shapes_hash = _generate_shapes_hash(existing_shapes, image_width, image_height)
    
    # 캐시에서 마스크 찾기
    try:
        cached_mask = _get_cached_exclusion_mask(shapes_hash, image_width, image_height)
        logger.debug(f"Cache hit for shapes hash: {shapes_hash[:8]}")
        return cached_mask
    except Exception:
        _exclusion_mask_cache_misses += 1
        logger.debug(f"Cache miss for shapes hash: {shapes_hash[:8]}")
        
        # 새로운 마스크 생성
        mask = create_exclusion_mask(existing_shapes, image_width, image_height)
        
        # 캐시 업데이트
        _get_cached_exclusion_mask.cache_clear()  # 캐시 클리어 (LRU 캐시 크기 유지)
        _get_cached_exclusion_mask(shapes_hash, image_width, image_height)
        
        return mask


def clear_exclusion_mask_cache() -> Dict[str, Any]:
    """exclusion mask 캐시 초기화"""
    cache_info = _get_cached_exclusion_mask.cache_info()
    _get_cached_exclusion_mask.cache_clear()
    
    stats = {
        "cleared_items": cache_info.currsize,
        "max_size": cache_info.maxsize,
        "hits": _exclusion_mask_cache_hits,
        "misses": _exclusion_mask_cache_misses
    }
    
    logger.info(f"Cleared exclusion mask cache: {stats}")
    return stats


def get_exclusion_mask_cache_stats() -> Dict[str, Any]:
    """exclusion mask 캐시 통계 반환"""
    cache_info = _get_cached_exclusion_mask.cache_info()
    
    stats = {
        "current_size": cache_info.currsize,
        "max_size": cache_info.maxsize,
        "hits": _exclusion_mask_cache_hits,
        "misses": _exclusion_mask_cache_misses,
        "hit_rate": _exclusion_mask_cache_hits / (_exclusion_mask_cache_hits + _exclusion_mask_cache_misses) if (_exclusion_mask_cache_hits + _exclusion_mask_cache_misses) > 0 else 0
    }
    
    logger.info(f"Exclusion mask cache stats: {stats}")
    return stats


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
            x = int(np.clip(getattr(point, 'x', 0), 0, image_width - 1))
            y = int(np.clip(getattr(point, 'y', 0), 0, image_height - 1))
            polygon_points.append([x, y])
        
        if len(polygon_points) >= 3:
            # polygon 영역을 마스크에서 제외 (0으로 설정)
            polygon_array = np.array(polygon_points, dtype=np.int32)
            cv2.fillPoly(exclusion_mask, [polygon_array], 0)
            
            logger.info(f"Excluded existing polygon: {shape.className} with {len(polygon_points)} points")
    
    return exclusion_mask


#=== UPDATE 20250826 Auto_labeling_v0.001 commit ===
def merge_masks_with_shared_boundary(new_mask: np.ndarray, existing_shapes: List[Any],
                                   image_width: int, image_height: int) -> Tuple[np.ndarray, List[Dict]]:
    """
    ### notion idea
    새로운 마스크(A)와 기존 마스크(B)를 병합하여 경계를 공유하는 새로운 마스크( A') 생성
    
    Args:
        new_mask: 새로운 SAM2 inference 결과 마스크 (A)
        existing_shapes: 기존 polygon 정보 리스트 (B)
        image_width: 이미지 너비
        image_height: 이미지 높이
    
    Returns:
        (merged_mask, shared_boundary_polygons):
            - merged_mask: B와 경계를 공유하는 새로운 마스크 A'
            - shared_boundary_polygons: B와 A'의 공유 경계 정보를 포함한 polygon 리스트
    
    처리 과정:
    1. B와 A가 맞닿은 부분에서는 B의 polygon 좌표 사용
    2. A의 나머지 부분은 A의 원래 polygon 좌표 사용
    3. B와 맞닿아있지만 polygon이 겹치지 않는 A' 생성
    4. void 영역이 없도록 B의 좌표와 정확히 맞닿도록 처리
    """
    # 1. 기존 마스크(B) 생성
    existing_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    existing_polygons = []
    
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
            # polygon을 마스크에 그리기
            polygon_array = np.array(polygon_points, dtype=np.int32)
            cv2.fillPoly(existing_mask, [polygon_array], 255)
            
            # polygon 정보 저장
            area = cv2.contourArea(polygon_array)
            perimeter = cv2.arcLength(polygon_array, True)
            
            # 바운딩 박스 계산
            x, y, w, h = cv2.boundingRect(polygon_array)
            
            existing_polygons.append({
                "class_name": getattr(shape, 'className', 'existing'),
                "confidence": 1.0,
                "mask_polygon": polygon_points,
                "mask_area": area,
                "mask_perimeter": perimeter,
                "bbox": [x, y, x + w, y + h],
                "source": "existing_shapes",
                "contour_id": getattr(shape, 'id', f"existing_{idx}"),
                "predicted_iou": 1.0
            })
    
    # 2. 새로운 마스크(A)와 B의 경계 찾기
    merged_mask = new_mask.copy()
    
    # B의 경계 추출
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated_existing = cv2.dilate(existing_mask, kernel, iterations=1)
    eroded_existing = cv2.erode(existing_mask, kernel, iterations=1)
    existing_boundary = dilated_existing - eroded_existing
    
    # A의 경계 추출
    dilated_new = cv2.dilate(new_mask, kernel, iterations=1)
    eroded_new = cv2.erode(new_mask, kernel, iterations=1)
    new_boundary = dilated_new - eroded_new
    
    # 공유 경계 찾기 (A와 B가 맞닿는 부분)
    shared_boundary = (dilated_existing & new_boundary) | (existing_boundary & dilated_new)
    
    # 3. B의 경계 좌표 추출
    boundary_contours, _ = cv2.findContours(shared_boundary.astype(np.uint8), 
                                          cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 4. A'의 polygon 생성 (B의 경계 좌표 활용)
    shared_boundary_polygons = []
    
    for idx, contour in enumerate(boundary_contours):
        # 경계 부분의 B polygon 좌표 찾기
        matching_b_points = []
        for shape in existing_shapes:
            if shape.type != "polygon" or not shape.points:
                continue
            
            # B의 polygon 포인트들 중 경계와 가까운 점들 찾기
            for point in shape.points:
                x = int(np.clip(getattr(point, 'x', 0), 0, image_width - 1))
                y = int(np.clip(getattr(point, 'y', 0), 0, image_height - 1))
                
                # 점이 공유 경계 근처에 있는지 확인
                # pointPolygonTest requires float tuple
                pt_tuple = (float(x), float(y))
                if cv2.pointPolygonTest(contour, pt_tuple, True) < 2:  # 2픽셀 이내
                    matching_b_points.append([x, y])
        
        # A의 나머지 부분 polygon 추출
        mask_without_boundary = merged_mask.copy()
        mask_without_boundary[shared_boundary > 0] = 0
        
        remaining_contours, _ = cv2.findContours(mask_without_boundary, 
                                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # A의 좌표와 B의 경계 좌표 결합
        for a_contour in remaining_contours:
            # A의 좌표 중 경계와 가까운 점들 찾기
            a_points = []
            # Properly handle contour shape (n, 1, 2) -> (n, 2)
            a_contour_reshaped = a_contour.reshape(-1, 2)
            for point in a_contour_reshaped:
                # Ensure coordinates are properly extracted as floats for pointPolygonTest
                x, y = float(point[0]), float(point[1])
                pt_tuple = (x, y)
                if cv2.pointPolygonTest(contour, pt_tuple, True) < 2:  # 2픽셀 이내
                    a_points.append([int(x), int(y)])
                else:
                    # 경계와 멀리 떨어진 A의 좌표는 그대로 사용
                    a_points.append([int(x), int(y)])
            
            # B의 경계 좌표와 A의 좌표를 순서대로 연결
            combined_points = _connect_boundary_points(a_points, matching_b_points)
            
            if len(combined_points) >= 3:
                # polygon 정보 생성
                polygon_array = np.array(combined_points, dtype=np.int32)
                area = cv2.contourArea(polygon_array)
                perimeter = cv2.arcLength(polygon_array, True)
                x, y, w, h = cv2.boundingRect(polygon_array)
                
                polygon_data = {
                    "class_name": "merged_segment",
                    "confidence": 1.0,
                    "mask_polygon": combined_points,
                    "mask_area": area,
                    "mask_perimeter": perimeter,
                    "bbox": [x, y, x + w, y + h],
                    "source": "merged_boundary",
                    "contour_id": f"merged_{idx}_{int(area)}_{int(time.time()*1000)%10000}",
                    "shared_boundary": True
                }
                shared_boundary_polygons.append(polygon_data)
    
    # 통계 로깅
    boundary_pixels = np.sum(shared_boundary)
    new_pixels = np.sum(merged_mask > 0)
    existing_pixels = np.sum(existing_mask > 0)
    
    logger.info(f"Mask merging: {boundary_pixels} shared boundary pixels, "
               f"{new_pixels} new pixels, {existing_pixels} existing pixels")
    
    return merged_mask, shared_boundary_polygons


def _connect_boundary_points(a_points: List[List[int]], b_points: List[List[int]]) -> List[List[int]]:
    """A의 좌표와 B의 경계 좌표를 순서대로 연결"""
    if not a_points or not b_points:
        return a_points or b_points
    
    # 시작점 찾기 (A의 점들 중 B의 경계와 가장 가까운 점)
    min_dist = float('inf')
    start_a_idx = 0
    start_b_idx = 0
    
    for i, a_point in enumerate(a_points):
        for j, b_point in enumerate(b_points):
            dist = np.sqrt((a_point[0] - b_point[0])**2 + (a_point[1] - b_point[1])**2)
            if dist < min_dist:
                min_dist = dist
                start_a_idx = i
                start_b_idx = j
    
    # A의 점들을 시작점부터 재정렬
    a_points = a_points[start_a_idx:] + a_points[:start_a_idx]
    
    # B의 점들을 시작점부터 재정렬
    b_points = b_points[start_b_idx:] + b_points[:start_b_idx]
    
    # A와 B의 점들을 번갈아가며 연결
    combined_points = []
    i, j = 0, 0
    while i < len(a_points) or j < len(b_points):
        if i < len(a_points):
            combined_points.append(a_points[i])
            i += 1
        if j < len(b_points):
            combined_points.append(b_points[j])
            j += 1
    
    return combined_points


def filter_mask_by_exclusion(mask: np.ndarray, exclusion_mask: np.ndarray) -> np.ndarray:
    """SAM2 마스크에서 기존 polygon 영역 제거"""
    return mask & exclusion_mask



#=== UPDATE 20250826 Auto_labeling_v0.001 commit ===
def check_points_in_existing_polygons(points: List[List[float]], existing_shapes: List[Any]) -> Dict[str, Any]:
    """
    새로운 입력 포인트들이 기존 polygon 영역 내에 있는지 체크
    
    Args:
        points: [[x, y], ...] 형태의 입력 포인트 리스트
        existing_shapes: 기존 polygon shape 리스트
        
    Returns:
        {
            "points_in_polygons": bool,  # 하나라도 기존 polygon 내에 있으면 True
            "covered_points": List[List[float]],  # 기존 polygon에 포함된 포인트들
            "free_points": List[List[float]],  # 기존 polygon에 포함되지 않은 포인트들
            "containing_polygons": List[str]  # 포인트를 포함하는 polygon의 class명들
        }
    """
    if not points or not existing_shapes:
        return {
            "points_in_polygons": False,
            "covered_points": [],
            "free_points": points if points else [],
            "containing_polygons": []
        }
    
    covered_points = []
    free_points = []
    containing_polygons = []
    
    for point in points:
        x, y = float(point[0]), float(point[1])
        point_covered = False
        
        for shape in existing_shapes:
            if shape.type != "polygon" or not shape.points:
                continue
                
            # polygon 포인트 변환
            polygon_points = []
            for shape_point in shape.points:
                # Pydantic 모델에서는 직접 속성 접근
                px = float(getattr(shape_point, 'x', 0))
                py = float(getattr(shape_point, 'y', 0))
                polygon_points.append([px, py])
            
            if len(polygon_points) >= 3:
                # OpenCV의 pointPolygonTest 사용하여 포인트가 polygon 내부에 있는지 확인
                polygon_array = np.array(polygon_points, dtype=np.float32)
                result = cv2.pointPolygonTest(polygon_array, (x, y), False)
                
                if result >= 0:  # 0: 경계, 1: 내부, -1: 외부
                    point_covered = True
                    class_name = getattr(shape, 'className', 'unknown')
                    if class_name not in containing_polygons:
                        containing_polygons.append(class_name)
                    break
        
        if point_covered:
            covered_points.append(point)
        else:
            free_points.append(point)
    
    points_in_polygons = len(covered_points) > 0
    
    if points_in_polygons:
        logger.info(f"Found {len(covered_points)}/{len(points)} points in existing polygons: {containing_polygons}")
    
    return {
        "points_in_polygons": points_in_polygons,
        "covered_points": covered_points,
        "free_points": free_points,
        "containing_polygons": containing_polygons
    }


#=== UPDATE 20250826 Auto_labeling_v0.001 commit ===
#=== ADVANCED MASK MERGING SYSTEM ===

def create_layered_mask(existing_shapes: List[Any], new_inference_mask: np.ndarray, 
                       image_width: int, image_height: int) -> np.ndarray:
    """
    기존 mask와 새 inference 결과를 레이어별로 구분하여 병합
    
    Args:
        existing_shapes: 기존 polygon shape 리스트
        new_inference_mask: 새로운 SAM2 inference 결과 마스크 (0,1)
        image_width: 이미지 너비
        image_height: 이미지 높이
    
    Returns:
        layered_mask: 레이어별 마스크 (0=배경, 1=기존mask, 2=새inference)
    """
    # 초기화: 모든 픽셀을 배경(0)으로 설정
    layered_mask = np.zeros((image_height, image_width), dtype=np.uint8)
    
    # 1단계: 새로운 inference 결과를 값 2로 설정
    if new_inference_mask is not None:
        # 마스크 크기 맞추기
        if new_inference_mask.shape != (image_height, image_width):
            new_inference_mask = cv2.resize(new_inference_mask, (image_width, image_height), 
                                          interpolation=cv2.INTER_NEAREST)
        
        # 새 inference 영역을 값 2로 설정
        layered_mask[new_inference_mask > 0] = 2
    
    # 2단계: 기존 polygon들을 값 1로 설정 (우선순위 높음)
    if existing_shapes:
        existing_mask = _create_existing_shapes_mask(existing_shapes, image_width, image_height)
        layered_mask[existing_mask > 0] = 1
    
    logger.info(f"Created layered mask: background={np.sum(layered_mask == 0)}, "
               f"existing={np.sum(layered_mask == 1)}, new={np.sum(layered_mask == 2)} pixels")
    
    return layered_mask


def _create_existing_shapes_mask(existing_shapes: List[Any], image_width: int, image_height: int) -> np.ndarray:
    """기존 shapes로부터 마스크 생성"""
    mask = np.zeros((image_height, image_width), dtype=np.uint8)
    
    for shape in existing_shapes:
        if shape.type != "polygon" or not shape.points:
            continue
            
        # polygon 포인트 변환
        polygon_points = []
        for point in shape.points:
            x = int(np.clip(getattr(point, 'x', 0), 0, image_width - 1))
            y = int(np.clip(getattr(point, 'y', 0), 0, image_height - 1))
            polygon_points.append([x, y])
        
        if len(polygon_points) >= 3:
            polygon_array = np.array(polygon_points, dtype=np.int32)
            cv2.fillPoly(mask, [polygon_array], 255)
    
    return mask


def extract_separated_polygons_from_layered_mask(layered_mask: np.ndarray, existing_shapes: List[Any] = None) -> Dict[str, List[Dict]]:
    """
    레이어별로 구분된 마스크에서 polygon들을 추출
    
    Args:
        layered_mask: 레이어별 마스크 (0=배경, 1=기존, 2=새로운)
        existing_shapes: 기존 shapes (좌표 재사용을 위해)
    
    Returns:
        {
            "existing_polygons": [...],  # 기존 mask 영역의 polygon들
            "new_polygons": [...]        # 새로운 inference 영역의 polygon들
        }
    """
    result = {
        "existing_polygons": [],
        "new_polygons": []
    }
    
    # 1. 기존 mask 영역 (값=1)에서 polygon 추출
    existing_mask = (layered_mask == 1).astype(np.uint8)
    if np.sum(existing_mask) > 0:
        existing_polygons = _extract_polygons_with_existing_coords(existing_mask, existing_shapes)
        result["existing_polygons"] = existing_polygons
    
    # 2. 새로운 inference 영역 (값=2)에서 polygon 추출
    new_mask = (layered_mask == 2).astype(np.uint8)
    if np.sum(new_mask) > 0:
        new_polygons = _extract_polygons_from_mask(new_mask, "new_inference")
        result["new_polygons"] = new_polygons
    
    logger.info(f"Extracted polygons: {len(result['existing_polygons'])} existing, "
               f"{len(result['new_polygons'])} new")
    
    return result


def _extract_polygons_with_existing_coords(mask: np.ndarray, existing_shapes: List[Any] = None) -> List[Dict]:
    """기존 좌표를 우선 사용하여 polygon 추출"""
    polygons = []
    
    if existing_shapes:
        # 기존 shapes의 좌표를 그대로 사용
        for idx, shape in enumerate(existing_shapes):
            if shape.type != "polygon" or not shape.points:
                continue
            
            # polygon 포인트 변환
            polygon_points = []
            for point in shape.points:
                x = int(np.clip(getattr(point, 'x', 0), 0, mask.shape[1] - 1))
                y = int(np.clip(getattr(point, 'y', 0), 0, mask.shape[0] - 1))
                polygon_points.append([x, y])
            
            if len(polygon_points) >= 3:
                # 해당 영역이 마스크에 실제로 존재하는지 확인
                polygon_array = np.array(polygon_points, dtype=np.int32)
                test_mask = np.zeros_like(mask)
                cv2.fillPoly(test_mask, [polygon_array], 255)
                
                # 겹치는 영역이 있으면 기존 좌표 사용
                overlap = np.sum((mask > 0) & (test_mask > 0))
                if overlap > 0:
                    area = cv2.contourArea(polygon_array)
                    perimeter = cv2.arcLength(polygon_array, True)
                    
                    polygon_data = {
                        "class_name": getattr(shape, 'className', 'existing'),
                        "confidence": 1.0,
                        "mask_polygon": polygon_points,
                        "mask_area": area,
                        "mask_perimeter": perimeter,
                        "source": "existing_coordinates",
                        "contour_id": getattr(shape, 'id', f"existing_{idx}")
                    }
                    polygons.append(polygon_data)
    
    return polygons


def _extract_polygons_from_mask(mask: np.ndarray, source_type: str) -> List[Dict]:
    """마스크에서 polygon들을 추출"""
    polygons = []
    
    # 모폴로지 연산으로 노이즈 제거
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # 컨투어 찾기
    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for idx, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        
        # 최소 면적 체크
        if area < 50:  # 너무 작은 영역 제외
            continue
        
        # 컨투어 단순화
        polygon_points = _simplify_contour(contour)
        if not polygon_points or len(polygon_points) < 3:
            continue
        
        # 바운딩 박스 계산
        x, y, w, h = cv2.boundingRect(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        polygon_data = {
            "class_name": "object",
            "confidence": 0.9,
            "mask_polygon": polygon_points,
            "mask_area": area,
            "mask_perimeter": perimeter,
            "circularity": circularity,
            "bbox": [x, y, x + w, y + h],
            "source": source_type,
            "contour_id": f"{source_type}_{idx}_{int(area)}_{int(time.time()*1000)%10000}"
        }
        polygons.append(polygon_data)
    
    return polygons