"""
Consolidated schemas for SAM2 API endpoints
Removes duplicate definitions and consolidates all SAM2-related schemas
"""
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from typing import ForwardRef


# Base schemas (existing)
class Point(BaseModel):
    x: float
    y: float


class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class SAM2Input(BaseModel):
    image: str  # base64 encoded image
    points: Optional[Union[List[Point], List[List[float]]]] = None  # 객체 배열 또는 좌표 배열
    boxes: Optional[Union[List[Box], List[List[float]]]] = None     # 객체 배열 또는 좌표 배열
    bbox: Optional[List[float]] = None  # 단일 bbox 지원 [x1, y1, x2, y2]
    text_prompt: Optional[str] = None


class Segment(BaseModel):
    segmentation: List[List[List[int]]]  # List of binary masks
    area: float
    bbox: List[float]  # [x1, y1, width, height]
    predicted_iou: float


class SAM2Response(BaseModel):
    success: bool
    message: str = "Success"
    segments: List[Segment]
    classes: List[str] = []  # 빈 클래스 리스트
    inference_time: float


# Extended schemas for shapes format (consolidated from sam2_inference.py)
class SAM2Point(BaseModel):
    """SAM2 포인트 프롬프트 (Point 확장)"""
    x: float
    y: float


class SAM2Box(BaseModel):
    """SAM2 박스 프롬프트 (Box 확장)"""
    x1: float
    y1: float
    x2: float
    y2: float


class Annotations(BaseModel):
    """Annotations 컨테이너 (새로운 요청 형식)"""
    imageId: Optional[str] = None
    imageUrl: Optional[str] = None
    shapes: Optional[List["Shape"]] = []
    marks: Optional[List] = []


class SAM2ShapesRequest(BaseModel):
    """SAM2 요청 (shapes 포맷) - 구버전과 신버전 모두 지원"""
    imageUrl: Optional[str] = None
    image: Optional[str] = None  # base64 encoded image
    imageId: Optional[str] = "image-0"
    imageWidth: Optional[int] = None
    imageHeight: Optional[int] = None
    points: Optional[Union[List[SAM2Point], List[List[float]]]] = None
    boxes: Optional[Union[List[SAM2Box], List[List[float]]]] = None
    bbox: Optional[List[float]] = None
    classes: Optional[List[str]] = ["object"]  # 기본 클래스
    minMaskAreaPercentage: Optional[float] = 1
    outputFormat: Optional[str] = "shapes"  # "shapes" 또는 "standard"
    existingShapes: Optional[List["Shape"]] = None  # 기존 polygon 영역 정보 (구버전)
    annotations: Optional[Annotations] = None  # 새로운 요청 형식
    
    def get_existing_shapes(self) -> List["Shape"]:
        """기존 polygon shapes 추출 - 새 형식 우선, 구 형식 fallback"""
        if self.annotations and self.annotations.shapes:
            return self.annotations.shapes
        elif self.existingShapes:
            return self.existingShapes
        else:
            return []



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


# Forward reference 업데이트
SAM2ShapesRequest.model_rebuild() 