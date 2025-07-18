from pydantic import BaseModel
from typing import List, Optional, Dict, Union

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