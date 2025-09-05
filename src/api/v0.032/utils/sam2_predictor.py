"""
SAM2 prediction utilities and prompt processing
"""
import torch
import numpy as np
from typing import List, Optional, Tuple, Any, Dict
from fastapi import HTTPException
from src.model_loader import get_model
import logging

logger = logging.getLogger(__name__)


class SAM2Predictor:
    """SAM2 모델 예측을 위한 유틸리티 클래스 (지연 로딩)"""
    
    def __init__(self):
        self.predictor = None
        self._model_loaded = False
    
    def _load_model(self):
        """SAM2 모델 지연 로딩"""
        if not self._model_loaded:
            try:
                self.predictor = get_model(model_type="sam2")
                if self.predictor is None:
                    raise HTTPException(status_code=500, detail="Failed to load SAM2 model")
                self._model_loaded = True
                logger.info("SAM2 model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load SAM2 model: {e}")
                raise HTTPException(status_code=500, detail=f"Failed to load SAM2 model: {str(e)}")
    
    def _ensure_model_loaded(self):
        """모델이 로드되었는지 확인하고 필요시 로드"""
        if not self._model_loaded:
            self._load_model()
    
    def prepare_prompts(self, points: Optional[List[Any]] = None, 
                       boxes: Optional[List[Any]] = None,
                       bbox: Optional[List[float]] = None) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """입력 프롬프트 준비"""
        point_coords = None
        point_labels = None
        box = None
        
        # 포인트 프롬프트 처리
        if points and len(points) > 0:
            point_coords, point_labels = self._process_points(points)
            
        # 박스 프롬프트 처리
        if bbox is not None:
            box = np.array(bbox)
        elif boxes and len(boxes) > 0:
            box = self._process_boxes(boxes)
        
        # 최소한 하나의 프롬프트는 있어야 함
        if point_coords is None and box is None:
            raise HTTPException(status_code=400, detail="At least one of points, boxes, or bbox must be provided")
        
        return point_coords, point_labels, box
    
    def _process_points(self, points: List[Any]) -> Tuple[np.ndarray, np.ndarray]:
        """포인트 프롬프트 처리"""
        if isinstance(points[0], list):
            # 배열 포맷: [[x, y], [x, y], ...]
            point_coords = np.array(points)
            point_labels = np.array([1] * len(points))
        else:
            # 객체 포맷: [{x, y, label?}, ...]
            if hasattr(points[0], 'x'):
                # Pydantic 모델
                point_coords = np.array([[p.x, p.y] for p in points])
                point_labels = np.array([getattr(p, 'label', 1) for p in points])
            else:
                # 딕셔너리
                point_coords = np.array([[p['x'], p['y']] for p in points])
                point_labels = np.array([p.get('label', 1) for p in points])
        
        return point_coords, point_labels
    
    def _process_boxes(self, boxes: List[Any]) -> np.ndarray:
        """박스 프롬프트 처리"""
        if isinstance(boxes[0], list):
            return np.array(boxes[0])
        else:
            # 객체 포맷
            if hasattr(boxes[0], 'x1'):
                # Pydantic 모델
                first_box = boxes[0]
                return np.array([first_box.x1, first_box.y1, first_box.x2, first_box.y2])
            else:
                # 딕셔너리
                first_box = boxes[0]
                return np.array([first_box['x1'], first_box['y1'], first_box['x2'], first_box['y2']])
    
    def predict(self, image: np.ndarray, point_coords: Optional[np.ndarray] = None,
                point_labels: Optional[np.ndarray] = None, 
                box: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """SAM2 예측 수행"""
        self._ensure_model_loaded()
        device = next(self.predictor.model.parameters()).device
        
        # 예측 파라미터 준비
        predict_kwargs = {"multimask_output": True}
        
        if point_coords is not None and point_labels is not None:
            predict_kwargs["point_coords"] = point_coords
            predict_kwargs["point_labels"] = point_labels
            
        if box is not None:
            predict_kwargs["box"] = box
        
        # 추론 실행
        try:
            if device.type == "cuda":
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    self.predictor.set_image(image)
                    masks, iou_predictions, _ = self.predictor.predict(**predict_kwargs)
            else:
                with torch.inference_mode():
                    self.predictor.set_image(image)
                    masks, iou_predictions, _ = self.predictor.predict(**predict_kwargs)
            
            return masks, iou_predictions
            
        finally:
            # 메모리 정리
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    def process_masks(self, masks: np.ndarray, iou_predictions: np.ndarray,
                     exclusion_mask: Optional[np.ndarray] = None,
                     min_mask_area_pixels: float = 0.0) -> List[Dict[str, Any]]:
        """마스크 처리 및 결과 생성"""
        results = []
        
        for idx, (mask, iou_pred) in enumerate(zip(masks, iou_predictions)):
            # 마스크를 numpy 배열로 변환
            if hasattr(mask, 'cpu'):
                mask_np = mask.cpu().numpy().astype(np.uint8)
            else:
                mask_np = mask.astype(np.uint8)
            
            # 기존 polygon 영역 제외
            if exclusion_mask is not None:
                from .mask_processing import filter_mask_by_exclusion
                mask_np = filter_mask_by_exclusion(mask_np, exclusion_mask)
            
            # 마스크 면적 확인
            mask_area = np.sum(mask_np)
            if mask_area < min_mask_area_pixels:
                logger.info(f"Skipping small mask: area={mask_area:.1f} < min={min_mask_area_pixels:.1f}")
                continue
            
            results.append({
                'mask': mask_np,
                'iou_prediction': float(iou_pred),
                'area': float(mask_area),
                'index': idx
            })
        
        return results