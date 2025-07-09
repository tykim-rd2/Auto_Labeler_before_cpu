#inference.py v0.02 add tykim 20250709
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
import cv2
import numpy as np
import requests
import json
from src.model_loader import load_model, get_model, unload_model
import os # os 모듈을 임포트합니다.
from datetime import datetime # datetime 모듈을 임포트합니다.
import time # time 모듈을 임포트합니다.
import csv # csv 모듈을 임포트합니다.
import logging # logging 모듈을 임포트합니다.

logger = logging.getLogger(__name__)

# InsecureRequestWarning 비활성화
requests.packages.urllib3.disable_warnings(requests.packages.urllib3.exceptions.InsecureRequestWarning)

router = APIRouter()

class LabelingRequest(BaseModel):
    imageUrl: str
    classes: List[str]

#v0.02
@router.post("/image/inference")
def auto_labeling_inference(request_data: LabelingRequest):
    start_time = time.time()  # 함수 시작 시간

    model = get_model()
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        model.set_classes(request_data.classes, model.get_text_pe(request_data.classes))
        
        request_time = time.time()
        response = requests.get(str(request_data.imageUrl), verify=False, timeout=30)
        response.raise_for_status()
        
        image_array = np.frombuffer(response.content, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if img is None or img.size == 0:
            raise HTTPException(status_code=400, detail="Invalid image data")
        
        download_time = time.time()
        
        logger.info(f"Original image shape: {img.shape}")
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        results = model.predict(
            img_rgb,
            imgsz=640,
            conf=0.25,  
            iou=0.5,   
            device="cpu",
            verbose=True, 
            save=False,
            show_boxes=False,
            show_labels=False
        )
        
        inference_time = time.time() 
        
        if not results:
            logger.warning("No results returned from model")
            return {"message": "Model returned empty results", "detections": []}
        
        result = results[0]
        logger.debug(f"Result type: {type(result)}")
        logger.debug(f"Has boxes: {hasattr(result, 'boxes') and result.boxes is not None}")
        
        if hasattr(result, 'boxes') and result.boxes is not None:
            logger.debug(f"Number of detections: {len(result.boxes)}")
            logger.debug(f"Box tensor shape: {result.boxes.xyxy.shape}")
        
        
        if not hasattr(result, 'boxes') or result.boxes is None or len(result.boxes) == 0:
            
            debug_path = f"./src/test_results/debug_input_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(debug_path, img)
            logger.warning(f"No detections found. Input saved to {debug_path}")
            
            return {
                "message": "No objects detected",
                "detections": [],
                "debug_info": {
                    "image_shape": img.shape,
                    "model_classes": list(model.names.values()) if hasattr(model, 'names') else [],
                    "requested_classes": request_data.classes
                }
            }

        #detection result
        detections = []
        boxes = result.boxes
        masks = getattr(result, 'masks', None)
        names = model.names
        
        for i in range(len(boxes)):
            box_coords = boxes.xyxy[i].cpu().numpy()
            x1, y1, x2, y2 = map(int, box_coords)
            
            class_id = int(boxes.cls[i].cpu().numpy())
            class_name = names[class_id]
            confidence = float(boxes.conf[i].cpu().numpy())
            
            detection_data = {
                "class_name": class_name,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
                "mask_polygon": None
            }
            if masks is not None and hasattr(masks, 'xy') and i < len(masks.xy):
                try:
                    mask_points = masks.xy[i]
                    if len(mask_points) > 0:
                        contour = np.array(mask_points, dtype=np.int32).reshape((-1, 1, 2))
                        detection_data["mask_polygon"] = contour.squeeze().tolist()
                except Exception as mask_error:
                    logger.error(f"Mask processing error: {mask_error}")
            
            detections.append(detection_data)
            
            # vis bbox
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(img, f"{confidence:.2f}", (x1, y1 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            if masks is not None and hasattr(masks, 'xy') and i < len(masks.xy):
                mask_points = masks.xy[i]
                if len(mask_points) > 0:
                    contour = np.array(mask_points, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(img, [contour], (0, 255, 0, 100)) 

        
        output_path = f"./src/test_results/output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        output_dir = os.path.dirname(output_path)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        cv2.imwrite(output_path, img)
        logger.info(f"Result saved to {output_path}")
        
        end_time = time.time() 

        processing_times = {
            "total_duration_ms": (end_time - start_time) * 1000,
            "request_to_download_ms": (download_time - request_time) * 1000,
            "inference_ms": (inference_time - download_time) * 1000,
            "post_processing_ms": (end_time - inference_time) * 1000
        }

        # time log to csv
        log_path = "./src/test_results/performance_log.csv"
        file_exists = os.path.isfile(log_path)
        with open(log_path, 'a', newline='') as csvfile:
            fieldnames = ['timestamp', 'total_duration_ms', 'request_to_download_ms', 'inference_ms', 'post_processing_ms']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()
            
            log_data = {'timestamp': datetime.now().isoformat()}
            log_data.update(processing_times)
            writer.writerow(log_data)

        return {
            "detections": detections,
            "total_objects": len(detections),
            "model_info": {
                "classes": list(names.values()),
                "device": str(model.device)
            },
            "processing_times": processing_times
        }
        
    except Exception as e:
        logger.error(f"Inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}") 