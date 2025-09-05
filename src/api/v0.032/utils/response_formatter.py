"""
Response formatting utilities for SAM2 API
"""
import uuid
import time
from typing import List, Dict, Any
from ..schemas.sam_request import SAMResponse, Segment
from ..schemas.sam2 import ShapePoint, Shape
import logging

logger = logging.getLogger(__name__)


# Using schemas from sam2.py instead of duplicating classes


def convert_sam2_to_shapes(detections: List[Dict[str, Any]], image_width: int, image_height: int,
                          image_id: str = "image-0", image_url: str = "") -> Dict[str, Any]:
    """SAM2 결과를 shapes format으로 변환"""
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
        points = _convert_polygon_to_shape_points(mask_polygon, image_width, image_height)
        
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


def _convert_polygon_to_shape_points(mask_polygon: List, image_width: int, image_height: int) -> List[ShapePoint]:
    """폴리곤 좌표를 ShapePoint 리스트로 변환"""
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
                
                points.append(ShapePoint(x=x, y=y))
    else:
        # 기존 형태: [x1, y1, x2, y2, ...]
        for i in range(0, len(mask_polygon), 2):
            if i + 1 < len(mask_polygon):
                x = float(mask_polygon[i])
                y = float(mask_polygon[i + 1])
                
                # 좌표 클리핑
                x = max(0, min(x, image_width))
                y = max(0, min(y, image_height))
                
                points.append(ShapePoint(x=x, y=y))
    
    return points


def create_sam_response(image_id: str, image_url: str, image_width: int, image_height: int,
                       segments: List[Dict[str, Any]], processing_time: float) -> SAMResponse:
    """SAM 응답 생성"""
    sam_segments = []
    
    for segment_data in segments:
        segment = Segment(
            id=segment_data["id"],
            score=segment_data["score"],
            area=segment_data["area"],
            bbox=segment_data["bbox"],
            points=segment_data["points"],
            metadata=segment_data.get("metadata", {})
        )
        sam_segments.append(segment)
    
    return SAMResponse(
        image_id=image_id,
        image_url=image_url,
        image_height=image_height,
        image_width=image_width,
        segments=sam_segments,
        processing_time=processing_time
    )


def create_segment_from_mask_result(mask_result: Dict[str, Any], existing_shapes_count: int = 0) -> Dict[str, Any]:
    """마스크 결과에서 세그먼트 생성"""
    from .mask_processing import extract_polygon_edges
    
    mask_np = mask_result['mask']
    iou_pred = mask_result['iou_prediction']
    area = mask_result['area']
    idx = mask_result['index']
    
    # polygon edge 좌표 추출
    edge_points = extract_polygon_edges(mask_np)
    
    if len(edge_points) < 3:
        logger.warning(f"Skipping mask with insufficient edge points: {len(edge_points)}")
        return None
    
    # 바운딩 박스 계산
    x_coords = [p[0] for p in edge_points]
    y_coords = [p[1] for p in edge_points]
    bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
    
    # 세그먼트 생성
    return {
        "id": f"sam2_avoid_{idx}_{int(time.time()*1000)%10000}",
        "score": float(iou_pred),
        "area": float(area),
        "bbox": bbox,
        "points": edge_points,
        "metadata": {
            "avoided_polygons": existing_shapes_count,
            "exclusion_applied": existing_shapes_count > 0,
            "original_iou": float(iou_pred)
        }
    }