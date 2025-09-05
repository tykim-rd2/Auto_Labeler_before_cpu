"""
Advanced Contour Simplification Utilities for v3.01
Provides quality-based and adaptive polygon simplification
"""
import cv2
import numpy as np
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

def _simplify_contour_adaptive(contour: np.ndarray, 
                              min_epsilon: float = 0.00001,
                              max_epsilon: float = 0.01,
                              target_reduction: float = 0.8,
                              preserve_corners: bool = True,
                              min_points: int = 8,
                              max_points: int = 500) -> List[List[float]]:
    """
    적응형 컨투어 단순화 - 형태를 최대한 보존하면서 점 개수 최적화
    
    Args:
        contour: 입력 컨투어
        min_epsilon: 최소 epsilon 값 (더 정밀)
        max_epsilon: 최대 epsilon 값 (더 단순)
        target_reduction: 목표 점 감소율 (0.8 = 20% 점만 유지)
        preserve_corners: 모서리 보존 여부
        min_points: 최소 유지 점 개수
        max_points: 최대 허용 점 개수
    
    Returns:
        단순화된 polygon 좌표 리스트
    """
    try:
        original_points = len(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # 작은 컨투어는 덜 단순화
        if original_points < 20:
            epsilon = min_epsilon * perimeter
        # 매우 큰 컨투어는 더 단순화
        elif original_points > 200:
            epsilon = max_epsilon * perimeter
        else:
            # 적응형 epsilon 계산
            epsilon = (min_epsilon + (max_epsilon - min_epsilon) * 
                      (original_points - 20) / 180) * perimeter
        
        # 모서리 감지 (선택적)
        if preserve_corners and original_points > 10:
            corners = _detect_corners(contour)
            if corners is not None and len(corners) > 0:
                # 모서리를 보존하는 단순화
                simplified = _simplify_preserving_corners(contour, corners, epsilon)
            else:
                simplified = cv2.approxPolyDP(contour, epsilon, True)
        else:
            simplified = cv2.approxPolyDP(contour, epsilon, True)
        
        # 점 개수 체크 및 재조정
        simplified_points = len(simplified)
        
        # 너무 많이 단순화된 경우
        if simplified_points < min_points and simplified_points < original_points:
            # epsilon 줄여서 재시도
            epsilon = min_epsilon * perimeter
            simplified = cv2.approxPolyDP(contour, epsilon, True)
        
        # 여전히 너무 많은 점이 있는 경우
        elif simplified_points > max_points:
            # epsilon 늘려서 재시도
            epsilon = max_epsilon * perimeter * 1.5
            simplified = cv2.approxPolyDP(contour, epsilon, True)
        
        # 목표 감소율에 맞추기 위한 이진 탐색
        elif abs(simplified_points - original_points * (1 - target_reduction)) > 5:
            simplified = _binary_search_epsilon(contour, perimeter, 
                                              target_reduction, 
                                              min_epsilon, max_epsilon)
        
        # 좌표 리스트로 변환
        if simplified.ndim == 3 and simplified.shape[2] == 2:
            polygon_points = simplified.squeeze().tolist()
        else:
            polygon_points = simplified.tolist()
        
        # 유효성 검사
        if not polygon_points or len(polygon_points) < 3:
            # 원본 사용
            if contour.ndim == 3:
                return contour.squeeze().tolist()
            return contour.tolist()
        
        logger.debug(f"Contour simplified: {original_points} -> {len(polygon_points)} points "
                    f"(epsilon={epsilon:.6f}, reduction={(1-len(polygon_points)/original_points)*100:.1f}%)")
        
        return polygon_points
        
    except Exception as e:
        logger.warning(f"Failed to simplify contour: {e}")
        if contour.ndim == 3:
            return contour.squeeze().tolist()
        return contour.tolist()


def _detect_corners(contour: np.ndarray, corner_threshold: float = 0.02) -> Optional[np.ndarray]:
    """
    Harris Corner Detection을 사용한 모서리 감지
    """
    try:
        # 컨투어를 이미지로 변환
        x, y, w, h = cv2.boundingRect(contour)
        mask = np.zeros((h + 10, w + 10), dtype=np.uint8)
        shifted_contour = contour - [x - 5, y - 5]
        cv2.drawContours(mask, [shifted_contour], -1, 255, 1)
        
        # Harris corner detection
        corners = cv2.cornerHarris(mask, blockSize=2, ksize=3, k=0.04)
        
        # 임계값 이상의 코너만 선택
        corner_points = np.where(corners > corner_threshold * corners.max())
        
        if len(corner_points[0]) > 0:
            # 원래 좌표계로 변환
            detected_corners = np.column_stack([
                corner_points[1] + x - 5,
                corner_points[0] + y - 5
            ])
            return detected_corners
        
    except Exception as e:
        logger.debug(f"Corner detection failed: {e}")
    
    return None


def _simplify_preserving_corners(contour: np.ndarray, 
                                corners: np.ndarray, 
                                epsilon: float) -> np.ndarray:
    """
    감지된 모서리를 보존하면서 컨투어 단순화
    """
    try:
        # 기본 단순화
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        
        # 모서리 근처 점들 추가
        corner_points = []
        for corner in corners:
            # 가장 가까운 컨투어 점 찾기
            distances = np.sum((contour.squeeze() - corner) ** 2, axis=1)
            nearest_idx = np.argmin(distances)
            corner_points.append(contour[nearest_idx])
        
        if corner_points:
            # 단순화된 컨투어와 모서리 점들 병합
            combined = np.vstack([simplified.squeeze(), np.array(corner_points).squeeze()])
            
            # 중복 제거 및 정렬
            unique_points = np.unique(combined, axis=0)
            
            # 컨투어 순서대로 정렬 (각도 기반)
            center = np.mean(unique_points, axis=0)
            angles = np.arctan2(unique_points[:, 1] - center[1], 
                              unique_points[:, 0] - center[0])
            sorted_indices = np.argsort(angles)
            
            return unique_points[sorted_indices].reshape(-1, 1, 2).astype(np.int32)
        
    except Exception as e:
        logger.debug(f"Corner preservation failed: {e}")
    
    return cv2.approxPolyDP(contour, epsilon, True)


def _binary_search_epsilon(contour: np.ndarray, 
                          perimeter: float,
                          target_reduction: float,
                          min_epsilon: float,
                          max_epsilon: float,
                          max_iterations: int = 10) -> np.ndarray:
    """
    이진 탐색으로 목표 감소율에 맞는 epsilon 찾기
    """
    original_points = len(contour)
    target_points = int(original_points * (1 - target_reduction))
    
    low = min_epsilon
    high = max_epsilon
    best_result = None
    best_diff = float('inf')
    
    for _ in range(max_iterations):
        mid = (low + high) / 2
        epsilon = mid * perimeter
        simplified = cv2.approxPolyDP(contour, epsilon, True)
        simplified_points = len(simplified)
        
        diff = abs(simplified_points - target_points)
        if diff < best_diff:
            best_diff = diff
            best_result = simplified
        
        if simplified_points > target_points:
            # 더 단순화 필요
            low = mid
        else:
            # 덜 단순화 필요
            high = mid
        
        # 충분히 가까우면 종료
        if diff <= 2:
            break
    
    return best_result if best_result is not None else cv2.approxPolyDP(contour, min_epsilon * perimeter, True)


def simplify_contour_quality_based(contour: np.ndarray,
                                   quality_level: str = "high",
                                   shape_complexity: Optional[float] = None) -> List[List[float]]:
    """
    품질 수준에 따른 컨투어 단순화
    
    Args:
        contour: 입력 컨투어
        quality_level: "low", "medium", "high", "ultra" 중 선택
        shape_complexity: 형태 복잡도 (0~1, None이면 자동 계산)
    
    Returns:
        단순화된 polygon 좌표
    """
    quality_settings = {
        "low": {
            "min_epsilon": 0.01,
            "max_epsilon": 0.05,
            "target_reduction": 0.9,
            "preserve_corners": False,
            "min_points": 4,
            "max_points": 50
        },
        "medium": {
            "min_epsilon": 0.001,
            "max_epsilon": 0.02,
            "target_reduction": 0.7,
            "preserve_corners": False,
            "min_points": 6,
            "max_points": 100
        },
        "high": {
            "min_epsilon": 0.0001,
            "max_epsilon": 0.01,
            "target_reduction": 0.5,
            "preserve_corners": True,
            "min_points": 8,
            "max_points": 200
        },
        "ultra": {
            "min_epsilon": 0.00001,
            "max_epsilon": 0.005,
            "target_reduction": 0.3,
            "preserve_corners": True,
            "min_points": 12,
            "max_points": 500
        }
    }
    
    settings = quality_settings.get(quality_level, quality_settings["high"])
    
    # 형태 복잡도 계산 (필요시)
    if shape_complexity is None:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter > 0:
            # Circularity: 1.0 = perfect circle, lower = more complex
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            shape_complexity = 1.0 - circularity
        else:
            shape_complexity = 0.5
    
    # 복잡도에 따라 설정 조정
    if shape_complexity > 0.7:  # 매우 복잡한 형태
        settings["min_points"] = int(settings["min_points"] * 1.5)
        settings["target_reduction"] *= 0.8  # 덜 감소
    
    return _simplify_contour_adaptive(
        contour,
        min_epsilon=settings["min_epsilon"],
        max_epsilon=settings["max_epsilon"],
        target_reduction=settings["target_reduction"],
        preserve_corners=settings["preserve_corners"],
        min_points=settings["min_points"],
        max_points=settings["max_points"]
    )


# 기존 함수를 대체할 새로운 인터페이스
def simplify_contour_refined(contour: np.ndarray, 
                            approx_epsilon: float = 0.0005,
                            quality: str = "high") -> List[List[float]]:
    """
    개선된 컨투어 단순화 함수 (기존 _simplify_contour 대체용)
    
    Args:
        contour: 입력 컨투어
        approx_epsilon: epsilon 값 (legacy 파라미터, quality가 우선)
        quality: "low", "medium", "high", "ultra" 중 선택
    
    Returns:
        단순화된 polygon 좌표
    """
    # quality 기반 단순화 우선 사용
    if quality in ["low", "medium", "high", "ultra"]:
        return simplify_contour_quality_based(contour, quality)
    
    # legacy 모드 (기존 방식)
    return _simplify_contour_adaptive(
        contour, 
        min_epsilon=approx_epsilon/10,
        max_epsilon=approx_epsilon*10,
        target_reduction=0.5,
        preserve_corners=True
    )