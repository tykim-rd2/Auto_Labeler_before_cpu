#v0.02
from ultralytics import YOLO
import torch

models = {}
def load_model():
    """YOLO 모델 로딩 및 검증"""
    try:
        model_path = "/app/yoloe-11l-seg-det.pt"
        model = YOLO(model_path)
        
        # 모델 검증
        model.info()  # 모델 정보 출력
        print(f"Classes: {model.names}")
        print(f"Device: {model.device}")
        
        # Warmup 추론으로 모델 준비
        dummy_img = torch.zeros(1, 3, 640, 640).to(model.device)
        _ = model(dummy_img)
        
        models["yolo_seg"] = model
        return True
    except Exception as e:
        print(f"Model loading failed: {e}")
        return False

def get_model():
    """Get the loaded YOLO model."""
    return models.get("yolo_seg")

def unload_model():
    """Unload the model and clear the dictionary."""
    models.clear()



#v0.01
# models = {}

# def load_model():
#     """Load the YOLO model into the `models` dictionary."""
#     models["yolo_seg"] = YOLO("/app/yoloe-11l-seg-det.pt")
#     #models["yolo_seg"] = YOLOE("/app/yoloe-11l-seg-det.pt")

