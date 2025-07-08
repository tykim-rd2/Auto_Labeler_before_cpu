from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List
import cv2
import numpy as np
import requests
import json
from src.model_loader import load_model, get_model, unload_model

# InsecureRequestWarning을 비활성화합니다.
requests.packages.urllib3.disable_warnings(requests.packages.urllib3.exceptions.InsecureRequestWarning)

router = APIRouter()

class LabelingRequest(BaseModel):
    imageUrl: str
    classes: List[str]

#v0.02
@router.post("/image/inference")
def auto_labeling_inference(request_data: LabelingRequest):
    model = get_model()
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    try:
        # 이미지 다운로드 및 전처리
        response = requests.get(str(request_data.imageUrl), verify=False, timeout=30)
        response.raise_for_status()
        
        image_array = np.frombuffer(response.content, np.uint8)
        img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if img is None or img.size == 0:
            raise HTTPException(status_code=400, detail="Invalid image data")
        
        print(f"Original image shape: {img.shape}")
        
        # RGB 변환 (OpenCV는 BGR, YOLO는 RGB)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 클래스 필터링 (옵션)
        class_indices = None
        if request_data.classes and hasattr(model, 'names'):
            name_to_idx = {v: k for k, v in model.names.items()}
            valid_indices = [name_to_idx[name] for name in request_data.classes if name in name_to_idx]
            class_indices = valid_indices if valid_indices else None
        
        # 추론 파라미터 최적화
        results = model.predict(
            img_rgb,
            classes=class_indices,
            imgsz=640,
            conf=0.1,  # 낮은 임계값으로 시작
            iou=0.5,   # NMS 임계값 조정
            device="cuda",
            verbose=True,  # 디버그 정보 출력
            save=False,
            show_boxes=True,
            show_labels=True
        )
        
        # 결과 검증 강화
        if not results:
            print("No results returned from model")
            return {"message": "Model returned empty results", "detections": []}
        
        result = results[0]
        print(f"Result type: {type(result)}")
        print(f"Has boxes: {hasattr(result, 'boxes') and result.boxes is not None}")
        
        if hasattr(result, 'boxes') and result.boxes is not None:
            print(f"Number of detections: {len(result.boxes)}")
            print(f"Box tensor shape: {result.boxes.xyxy.shape}")
        
        # Detection이 없는 경우 상세 디버깅
        if not hasattr(result, 'boxes') or result.boxes is None or len(result.boxes) == 0:
            # 원본 이미지 저장 (디버깅용)
            debug_path = "./test_results/debug_input.jpg"
            cv2.imwrite(debug_path, img)
            print(f"No detections found. Input saved to {debug_path}")
            
            return {
                "message": "No objects detected",
                "detections": [],
                "debug_info": {
                    "image_shape": img.shape,
                    "model_classes": list(model.names.values()) if hasattr(model, 'names') else [],
                    "requested_classes": request_data.classes
                }
            }

        # Detection 결과 처리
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
            
            # 마스크 처리 (Segmentation 모델용)
            if masks is not None and hasattr(masks, 'xy') and i < len(masks.xy):
                try:
                    mask_points = masks.xy[i]
                    if len(mask_points) > 0:
                        contour = np.array(mask_points, dtype=np.int32).reshape((-1, 1, 2))
                        detection_data["mask_polygon"] = contour.squeeze().tolist()
                except Exception as mask_error:
                    print(f"Mask processing error: {mask_error}")
            
            detections.append(detection_data)
            
            # 시각화
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # 결과 이미지 저장
        output_path = "./test_results/output.jpg"
        cv2.imwrite(output_path, img)
        print(f"Result saved to {output_path}")
        
        return {
            "detections": detections,
            "total_objects": len(detections),
            "model_info": {
                "classes": list(names.values()),
                "device": str(model.device)
            }
        }
        
    except Exception as e:
        print(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

#v0.01
# @router.post("/image/inference")
# def auto_labeling_inference(request_data: LabelingRequest):
#     """
#     Performs auto-labeling inference based on an image URL and text prompts (classes).
#     """
#     model = get_model()
#     if model is None:
#         raise HTTPException(status_code=500, detail="Model is not loaded.")

#     try:
#         response = requests.get(str(request_data.imageUrl), verify=False)
#         response.raise_for_status()  # Raise an exception for bad status codes
        
#         image_array = np.frombuffer(response.content, np.uint8)
#         img = cv2.imdecode(image_array, cv2.IMREAD_COLOR) #image_array is a numpy array
#         print(img.shape)
        
#         if img is None:
#             raise HTTPException(status_code=400, detail="Could not decode image from the provided URL.")
            
#         # The 'classes' argument in model.predict expects a list of integers (class indices).
#         class_indices = None
#         if request_data.classes:
#             name_to_idx = {v: k for k, v in model.names.items()}
#             valid_indices = [name_to_idx[name] for name in request_data.classes if name in name_to_idx]
#             if valid_indices:
#                 class_indices = valid_indices

#         # Perform inference
#         results = model.predict(img, classes=class_indices, imgsz=640, conf=0.25, iou=0.7, device="cuda")
        
#         # Check if there are any detections
#         #test code
#         if not results or not results[0].boxes:
#             cv2.imwrite("./test_results/output.jpg", img) # Save original image if no detection
#             return {"message": "No objects detected.", "detections": []}

#         # Create a copy for the overlay
#         overlay = img.copy()
        
#         detections = []
        
#         boxes = results[0].boxes
#         masks = results[0].masks
#         names = results[0].names
#         print(names)

#         # Check if masks are available
#         has_masks = masks is not None and masks.xy is not None and len(masks.xy) > 0

#         for i in range(len(boxes)):
#             # Bounding Box
#             box_coords = boxes[i].xyxy.tolist()[0]
#             x1, y1, x2, y2 = map(int, box_coords)

#             # Class and Confidence
#             class_id = int(boxes[i].cls)
#             class_name = names[class_id]
#             confidence = float(boxes[i].conf)

#             detection_data = {
#                 "class_name": class_name,
#                 "confidence": confidence,
#                 "bbox": [x1, y1, x2, y2],
#                 "mask_polygon": None
#             }

#             # Draw bounding box on the original image
#             label = f"{class_name}: {confidence:.2f}"
#             cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
#             cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

#             # Handle mask
#             if has_masks and i < len(masks.xy):
#                 mask_points = masks.xy[i]
#                 contour = np.array(mask_points, dtype=np.int32).reshape((-1, 1, 2))
                
#                 # Draw mask on the overlay
#                 cv2.fillPoly(overlay, [contour], (0, 255, 0))
                
#                 # Add polygon to response data
#                 detection_data["mask_polygon"] = contour.squeeze().tolist()
            
#             detections.append(detection_data)
        
#         # Blend the overlay with the original image
#         alpha = 0.4
#         cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

#         # Save the final image with detections
#         cv2.imwrite("./test_results/output.jpg", img)

#         # Return the structured detection data
#         return detections
        
#     except requests.exceptions.RequestException as e:
#         raise HTTPException(status_code=400, detail=f"Could not fetch image from URL: {e}")
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"An error occurred: {e}") 