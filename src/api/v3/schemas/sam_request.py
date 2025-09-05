from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class Point(BaseModel):
    """클릭 포인트 프롬프트"""
    x: float = Field(..., description="X 좌표")
    y: float = Field(..., description="Y 좌표")
    label: int = Field(..., description="1: 전경(객체), 0: 배경", ge=0, le=1)

class Box(BaseModel):
    """바운딩 박스 프롬프트"""
    x1: float = Field(..., description="왼쪽 상단 X 좌표")
    y1: float = Field(..., description="왼쪽 상단 Y 좌표")
    x2: float = Field(..., description="오른쪽 하단 X 좌표")
    y2: float = Field(..., description="오른쪽 하단 Y 좌표")

class ExistingShape(BaseModel):
    """기존 polygon 영역 정보"""
    id: str = Field(..., description="Shape 고유 ID")
    type: str = Field(..., description="Shape 타입 (polygon)")
    classId: str = Field(..., description="클래스 ID")
    className: str = Field(..., description="클래스 이름")
    points: List[Dict[str, float]] = Field(..., description="기존 polygon 포인트들 [{'x': float, 'y': float}, ...]")
    isClosed: bool = Field(True, description="닫힌 polygon 여부")

class SAMRequest(BaseModel):
    """SAM2 추론 요청 (기존 polygon 회피 기능 포함)"""
    image_url: str = Field(..., description="이미지 URL")
    image_id: Optional[str] = Field(None, description="이미지 ID (없으면 자동 생성)")
    image_width: int = Field(..., description="이미지 너비")
    image_height: int = Field(..., description="이미지 높이")
    existing_shapes: Optional[List[ExistingShape]] = Field(
        default=None, 
        description="회피해야 할 기존 polygon 영역들"
    )
    points: Optional[List[Point]] = Field(None, description="클릭 포인트 프롬프트 목록")
    boxes: Optional[List[Box]] = Field(None, description="바운딩 박스 프롬프트 목록")
    min_mask_area_percentage: float = Field(
        default=0.05,
        description="최소 마스크 면적 비율 (이미지 면적 대비 %)",
        ge=0.0,
        le=100.0
    )
    avoid_existing_polygons: bool = Field(
        default=True,
        description="기존 polygon 영역 회피 여부"
    )

class Segment(BaseModel):
    """세그멘테이션 결과"""
    id: str = Field(..., description="세그먼트 고유 ID")
    score: float = Field(..., description="신뢰도 점수", ge=0.0, le=1.0)
    area: float = Field(..., description="마스크 면적 (픽셀 단위)")
    bbox: List[float] = Field(..., description="바운딩 박스 [x1, y1, x2, y2]")
    points: List[List[float]] = Field(..., description="마스크 폴리곤 좌표 [[x1, y1], [x2, y2], ...]")
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="추가 메타데이터 (circularity, perimeter 등)"
    )

class SAMResponse(BaseModel):
    """SAM2 추론 응답"""
    image_id: str = Field(..., description="이미지 ID")
    image_url: str = Field(..., description="이미지 URL")
    image_height: int = Field(..., description="이미지 높이")
    image_width: int = Field(..., description="이미지 너비")
    segments: List[Segment] = Field(..., description="세그멘테이션 결과 목록")
    processing_time: float = Field(..., description="처리 시간 (초)") 