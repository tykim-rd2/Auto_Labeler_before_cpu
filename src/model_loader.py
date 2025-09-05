#v0.03
from ultralytics import YOLOE
import torch
import os
import cv2
import numpy as np
# SAM2 import 비활성화
# from src.models.sam2.sam2.build_sam import build_sam2
# from src.models.sam2.sam2.sam2_image_predictor import SAM2ImagePredictor

models = {}
model_info = {"name": "default_model"}

def load_sam2_model():
    """SAM2 모델 로딩 및 검증"""
    # 현재 디렉토리 저장
    current_dir = os.getcwd()
    
    try:
        # SAM2 디렉토리로 이동 (Hydra가 올바른 경로에서 config를 찾도록)
        sam2_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "sam2")
        os.chdir(sam2_dir)
        
        # 상대 경로로 설정 (Hydra가 요구하는 방식)
        checkpoint = "checkpoints/sam2.1_hiera_large.pt"
        model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"  # sam2 패키지 내의 상대 경로
        
        # 파일 존재 확인
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
        if not os.path.exists(os.path.join("sam2", model_cfg)):
            raise FileNotFoundError(f"Config file not found: sam2/{model_cfg}")
        
        predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint))
        
        # 원래 디렉토리로 복귀
        os.chdir(current_dir)
        
        # Warmup 추론으로 모델 준비 (더 작은 이미지로 효율적인 워밍업)
        device = next(predictor.model.parameters()).device
        if device.type == "cuda":
            # CUDA 환경에서만 autocast 사용
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)  # 더 작은 크기
                predictor.set_image(dummy_img)
                _ = predictor.predict(
                    point_coords=np.array([[320, 240]]),  # 중앙점
                    point_labels=np.array([1]),
                    multimask_output=False  # 단일 마스크로 더 빠르게
                )
        else:
            # CPU 환경에서는 autocast 없이
            with torch.inference_mode():
                dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
                predictor.set_image(dummy_img)
                _ = predictor.predict(
                    point_coords=np.array([[320, 240]]),
                    point_labels=np.array([1]),
                    multimask_output=False
                )
        
        print(f"SAM2 model warmed up successfully on {device}")
        
        models["sam2"] = predictor
        model_info["name"] = "sam2.1_hiera_large"
        return True
    except Exception as e:
        # 오류 발생시에도 원래 디렉토리로 복귀
        os.chdir(current_dir)
        print(f"SAM2 Model loading failed: {e}")
        return False

def load_yolo_model():
    """YOLO 모델 로딩 및 검증"""
    try:
        model_path = "/app/src/models/UNPAVED_BASE_WEIGHT/drivable_yoloe11l-pf-seg_7cls.pt"
        """
        classes info
        names:
            0: background
            1: person
            2: drivable_unpaved
            3: drivable_paved
            4: tree
            5: obstacle
            6: dummy
        """
        model = YOLOE(model_path)
        
        # 모델 검증
        model.info()  # 모델 정보 출력
        print(f"Classes: {model.names}")
        print(f"Device: {model.device}")
        
        # Warmup 추론으로 모델 준비
        dummy_img = torch.zeros(1, 3, 640, 640).to(model.device)
        _ = model(dummy_img)
        
        models["yolo_seg"] = model
        # 모델 이름 저장
        model_info["name"] = os.path.splitext(os.path.basename(model_path))[0]
        return True
    except Exception as e:
        print(f"YOLO Model loading failed: {e}")
        return False

def load_model(model_type="yolo"):
    """모델 로딩 - 모델 타입에 따라 다른 모델 로드"""
    if model_type == "yolo":
        return load_yolo_model()
    elif model_type == "sam2":
        return load_sam2_model()
    else:
        print(f"Unknown model type: {model_type}")
        return False

def get_model(model_type="yolo"):
    """Get the loaded model."""
    model_key = "yolo_seg" if model_type == "yolo" else "sam2"
    if model_key not in models:
        if not load_model(model_type):
            return None
    return models.get(model_key)

def get_model_name():
    """Get the name of the loaded model."""
    return model_info["name"]

def unload_model():
    """Unload the model and clear the dictionary."""
    models.clear()
    model_info["name"] = "default_model"

#v0.01
# models = {}

# def load_model():
#     """Load the YOLO model into the `models` dictionary."""
#     models["yolo_seg"] = YOLO("/app/yoloe-11l-seg-det.pt")
#     #models["yolo_seg"] = YOLOE("/app/yoloe-11l-seg-det.pt")

