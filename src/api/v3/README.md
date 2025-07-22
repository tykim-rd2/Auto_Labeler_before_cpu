# Auto Labeler API v3 - SAM2 Interactive Segmentation

## 📋 Overview

API v3 is a dedicated **Interactive Segmentation** API based on Meta's SAM2 (Segment Anything Model 2). 
Unlike automatic detection with YOLO-based models, it performs precise segmentation through **user-provided prompts (points, boxes)**.

### **Key Features**

- **Interactive Prompting**: Precise segmentation through Point & Box prompts
- **Polygon Avoidance**: Automatically avoid existing labeled polygon areas
- **Edge Detection**: Optimized polygon edge coordinate extraction
- **Real-time Processing**: Fast inference with GPU acceleration
- **Intelligent Caching**: Performance optimization through image caching

### **Differences from API v1/v2**

| Feature | v1/v2 (YOLO) | v3 (SAM2) |
|---------|--------------|-----------|
| **Detection Method** | Automatic | Interactive (Prompt-based) |
| **Input** | Image + Classes | Image + Points/Boxes |
| **Precision** | General Purpose | High Precision |
| **Use Case** | Batch Processing | Manual Refinement |
| **Polygon Avoidance** | 

---

## **API Structure**

```
src/api/v3/
├── README.md                    # This documentation
├── endpoints/
│   ├── sam2_inference.py       # SAM2 segmentation endpoints
│   └── sample.py               # Sample/test endpoints
└── schemas/
    ├── sam_request.py          # Request/Response schemas
    ├── sam2.py                 # SAM2-specific schemas
    └── sample.py               # Sample schemas
```

---

## **API Endpoints**

### **1. SAM2 Interactive Segmentation**

#### **`POST /api/v3/sam/inference/shapes`**

Performs basic SAM2 interactive segmentation.

**Request Schema:**
```json
{
  "imageUrl": "https://example.com/image.jpg",
  "imageId": "image-001",
  "imageWidth": 1280,
  "imageHeight": 720,
  "points": [
    {"x": 640, "y": 360}
  ],
  "boxes": [
    {"x1": 100, "y1": 100, "x2": 300, "y2": 300}
  ],
  "classes": ["object"],
  "minMaskAreaPercentage": 5.0,
  "outputFormat": "shapes"
}
```

**Response Schema:**
```json
{
  "imageId": "image-001",
  "imageUrl": "https://example.com/image.jpg",
  "shapes": [
    {
      "id": "sam2_seg0_1234",
      "type": "polygon",
      "classId": "object",
      "className": "object", 
      "points": [
        {"x": 100.5, "y": 200.3, "isHighlighted": false, "isSelected": false}
      ],
      "isClosed": true,
      "metadata": {
        "confidence": 0.95,
        "predicted_iou": 0.92,
        "mask_area": 15680
      }
    }
  ],
  "imageWidth": 1280,
  "imageHeight": 720,
  "processing_times": {
    "total_duration_ms": 2100,
    "inference_ms": 1800,
    "post_processing_ms": 300
  }
}
```

---

### **2. Polygon Avoidance Segmentation** **NEW**

#### **`POST /api/v3/sam/inference/avoid-polygons`**

Performs segmentation while avoiding existing labeled polygon areas.

**Request Schema:**
```json
{
  "image_url": "https://example.com/image.jpg",
  "image_id": "image-001",
  "image_width": 1280,
  "image_height": 720,
  "existing_shapes": [
    {
      "id": "existing_tree_1",
      "type": "polygon",
      "classId": "tree",
      "className": "tree",
      "points": [
        {"x": 867.67, "y": 429.40},
        {"x": 884.95, "y": 394.84},
        {"x": 900.12, "y": 380.25}
      ],
      "isClosed": true
    }
  ],
  "points": [
    {"x": 640, "y": 360, "label": 1}
  ],
  "boxes": [
    {"x1": 500, "y1": 200, "x2": 800, "y2": 600}
  ],
  "avoid_existing_polygons": true,
  "min_mask_area_percentage": 3.0
}
```

**Response Schema:**
```json
{
  "image_id": "image-001",
  "image_url": "https://example.com/image.jpg",
  "image_height": 720,
  "image_width": 1280,
  "segments": [
    {
      "id": "sam2_avoid_0_5678",
      "score": 0.95,
      "area": 12450.0,
      "bbox": [520, 220, 780, 580],
      "points": [[520, 220], [780, 220], [780, 580], [520, 580]],
      "metadata": {
        "avoided_polygons": 1,
        "exclusion_applied": true,
        "original_iou": 0.95,
        "circularity": 0.78
      }
    }
  ],
  "processing_time": 2.456
}
```

---

### **3. Cache Management**

#### **`GET /api/v3/cache/stats`**
Returns image cache statistics.

#### **`DELETE /api/v3/cache/clear`**
Clears the entire cache.

---

## **Usage Examples**

### **cURL Examples**

#### **1. Basic Interactive Segmentation**
```bash
curl -X POST "http://localhost:8000/api/v3/sam/inference/shapes" \
-H "Content-Type: application/json" \
-d '{
  "imageUrl": "https://ultralytics.com/images/bus.jpg",
  "imageId": "bus-001",
  "imageWidth": 1280,
  "imageHeight": 720,
  "points": [
    {"x": 640, "y": 360}
  ],
  "classes": ["vehicle"],
  "minMaskAreaPercentage": 5.0
}'
```

#### **2. Polygon Avoidance Segmentation**
```bash
curl -X POST "http://localhost:8000/api/v3/sam/inference/avoid-polygons" \
-H "Content-Type: application/json" \
-d '{
  "image_url": "/DATA/sample_image.jpg",
  "image_id": "road-001", 
  "image_width": 1280,
  "image_height": 720,
  "existing_shapes": [
    {
      "id": "existing_tree_1",
      "type": "polygon",
      "classId": "tree",
      "className": "tree",
      "points": [
        {"x": 867.67, "y": 429.40},
        {"x": 884.95, "y": 394.84},
        {"x": 900.12, "y": 380.25},
        {"x": 880.45, "y": 450.12}
      ],
      "isClosed": true
    }
  ],
  "points": [
    {"x": 640, "y": 360, "label": 1}
  ],
  "avoid_existing_polygons": true,
  "min_mask_area_percentage": 3.0
}'
```

#### **3. Cache Management**
```bash
# Check cache statistics
curl -X GET "http://localhost:8000/api/v3/cache/stats"

# Clear cache
curl -X DELETE "http://localhost:8000/api/v3/cache/clear"
```

---

### **Python Examples**

#### **1. Basic Usage with requests**
```python
import requests
import json

# SAM2 Interactive Segmentation
url = "http://localhost:8000/api/v3/sam/inference/shapes"
payload = {
    "imageUrl": "https://example.com/image.jpg",
    "imageId": "test-001",
    "imageWidth": 1280,
    "imageHeight": 720,
    "points": [{"x": 640, "y": 360}],
    "classes": ["object"],
    "minMaskAreaPercentage": 5.0
}

response = requests.post(url, json=payload)
result = response.json()

print(f"Detected {len(result['shapes'])} segments")
for shape in result['shapes']:
    print(f"- {shape['className']}: {len(shape['points'])} points")
```

#### **2. Polygon Avoidance Usage**
```python
import requests

# Polygon Avoidance Segmentation
url = "http://localhost:8000/api/v3/sam/inference/avoid-polygons"
payload = {
    "image_url": "/path/to/image.jpg",
    "image_id": "avoid-test-001",
    "image_width": 1280,
    "image_height": 720,
    "existing_shapes": [
        {
            "id": "tree_1",
            "type": "polygon",
            "classId": "tree",
            "className": "tree", 
            "points": [
                {"x": 100, "y": 100},
                {"x": 200, "y": 100},
                {"x": 200, "y": 200},
                {"x": 100, "y": 200}
            ],
            "isClosed": True
        }
    ],
    "points": [{"x": 300, "y": 300, "label": 1}],
    "avoid_existing_polygons": True,
    "min_mask_area_percentage": 3.0
}

response = requests.post(url, json=payload)
result = response.json()

print(f"Processing time: {result['processing_time']:.2f}s")
print(f"Found {len(result['segments'])} new segments")
for segment in result['segments']:
    avoided = segment['metadata']['avoided_polygons']
    print(f"- Segment {segment['id']}: avoided {avoided} existing polygons")
```

---

## **Configuration Options**

### **Request Parameters**

#### **Common Parameters**
- **`imageUrl/image_url`** (string): Image URL or local file path
- **`imageId/image_id`** (string): Image identifier
- **`imageWidth/image_width`** (int): Image width
- **`imageHeight/image_height`** (int): Image height
- **`minMaskAreaPercentage/min_mask_area_percentage`** (float): Minimum mask area ratio (0-100%)

#### **Prompt Parameters**
- **`points`** (array): Click point prompts
  - **`x, y`** (float): Coordinates
  - **`label`** (int): 1=foreground, 0=background (Avoidance API only)
- **`boxes`** (array): Bounding box prompts
  - **`x1, y1, x2, y2`** (float): Box coordinates

#### **Polygon Avoidance Parameters**
- **`existing_shapes`** (array): Existing polygons to avoid
- **`avoid_existing_polygons`** (bool): Enable avoidance feature

### **Advanced Options**

#### **Image Processing**
- **Base64 Support**: Support for base64 encoded images in `image` field
- **Local File Support**: Access local files with absolute paths
- **URL Caching**: Cache utilization for repeated URL requests

#### **Output Optimization**
- **Edge Simplification**: Polygon simplification with `approx_epsilon` parameter
- **Area Filtering**: Automatic removal of masks below minimum area
- **Multi-mask Output**: Selection of optimal mask from multiple candidates

---

## **Performance & Optimization**

### **Performance Metrics**

| Operation | Avg Response Time | GPU Memory | Accuracy |
|-----------|-------------------|------------|----------|
| **Basic Segmentation** | ~2.1s | ~2GB | 92% IoU |
| **Polygon Avoidance** | ~2.5s | ~2.2GB | 90% IoU |
| **Cached Image** | ~1.8s | ~2GB | 92% IoU |

### **Optimization Tips**

1. **Image Size Optimization**
   - Recommended: 1024x1024 or smaller
   - Maximum: 1280x1280
   - Smaller images = faster processing

2. **Prompt Optimization**
   - Provide accurate point/box prompts
   - Place points at object centers
   - Use appropriate box sizes

3. **Cache Utilization**
   - Maintain URL consistency for repeated use
   - ~15% performance improvement on cache hits
   - Regular cache cleanup recommended

4. **Memory Management**
   - Automatic GPU memory cleanup on shortage
   - Clear cache after large image processing
   - Sequential requests for batch processing

---

## **Error Handling**

### **HTTP Status Codes**

| Code | Description | Cause | Solution |
|------|-------------|-------|----------|
| **200** | Success | Normal processing | - |
| **400** | Bad Request | Invalid input data | Check request format |
| **422** | Unprocessable Entity | Model busy | Retry after delay |
| **429** | Too Many Requests | Queue overflow | Adjust request interval |
| **500** | Internal Server Error | Server error | Check logs |

### **Common Error Scenarios**

#### **1. Image Loading Errors**
```json
{
  "detail": "Failed to load image from URL",
  "status_code": 400
}
```
**Solution**: Verify image URL validity and network connection

#### **2. Model Busy Error**
```json
{
  "detail": "Model is currently busy processing another request",
  "status_code": 422,
  "retry_after": 5
}
```
**Solution**: Retry after 5 seconds

#### **3. Insufficient Prompts Error**
```json
{
  "detail": "At least one of points or boxes must be provided",
  "status_code": 400
}
```
**Solution**: Add point or box prompts

#### **4. GPU Memory Error**
```json
{
  "detail": "SAM2 inference failed: GPU memory exhausted",
  "status_code": 500
}
```
**Solution**: Reduce image size, retry later

---

## **Technical Details**

### **SAM2 Model Information**

- **Model**: SAM2.1 Hiera Large
- **Checkpoint**: `sam2.1_hiera_large.pt`
- **Config**: `sam2.1_hiera_l.yaml`
- **Input Resolution**: Dynamic (up to 1280x1280)
- **Output**: Multi-scale masks with IoU predictions

### **Architecture Components**

#### **1. Polygon Avoidance System**
```python
def create_exclusion_mask(existing_shapes, image_width, image_height):
    """Create mask excluding existing polygons"""
    exclusion_mask = np.ones((image_height, image_width), dtype=np.uint8)
    
    for shape in existing_shapes:
        polygon_points = [(p['x'], p['y']) for p in shape.points]
        cv2.fillPoly(exclusion_mask, [np.array(polygon_points)], 0)
    
    return exclusion_mask
```

#### **2. Edge Detection & Optimization**
```python
def extract_polygon_edges(mask, approx_epsilon=0.002):
    """Extract optimized polygon edges from mask"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = max(contours, key=cv2.contourArea)
    
    perimeter = cv2.arcLength(largest_contour, True)
    epsilon = approx_epsilon * perimeter
    simplified_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
    
    return simplified_contour.squeeze().tolist()
```

### **Dependencies**

- **torch**: SAM2 model execution
- **opencv-python**: Image processing and contour extraction
- **numpy**: Numerical operations
- **PIL**: Image loading
- **fastapi**: REST API framework
- **pydantic**: Data validation

---

## **Testing & Development**

### **Test Files**

- **`tests/test_api.json`**: Real polygon data examples
- **`tests/visualize_response.py`**: API response visualization tool
- **`tests/validate_shapes_results.py`**: Result validation script

### **Development Setup**

1. **Download Model Weights**
   ```bash
   cd src/models/sam2/checkpoints
   ./download_ckpts.sh
   ```

2. **Run Development Environment**
   ```bash
   docker-compose up -d --build
   ```

3. **Check API Documentation**
   ```
   http://localhost:8000/docs#/sam2
   ```

### 📊 **Monitoring & Debugging**

#### **Log Monitoring**
```bash
# Real-time log monitoring
docker logs -f auto_labeler_v3

# Specific time period logs
grep "2025-07-22 10:" src/logs/2025-07-22_app.log
```

#### **Performance Monitoring**
```bash
# Check cache statistics
curl http://localhost:8000/api/v3/cache/stats

# Check GPU memory usage
nvidia-smi
```

---

## **References & Resources**

### **External Links**

- **SAM2 Official Repository**: https://github.com/facebookresearch/segment-anything-2
- **SAM2 Paper**: [Segment Anything in Images and Videos](https://ai.meta.com/research/publications/segment-anything-in-images-and-videos/)
- **FastAPI Documentation**: https://fastapi.tiangolo.com/

### **Internal Documentation**

- **Main README**: `../../README.md` - Complete project overview
- **Cache Policy**: `../../../docs/CACHE_POLICY.md` - Detailed caching policy
- **Model Integration**: `../../../docs/Computer_Vision_Model_Integration_Depth_Anything_V2_SAM_2.0_and_CLIP.md`

---

## **Support & Troubleshooting**

### **FAQ**

**Q: What's the difference between SAM2 and YOLO?**
A: YOLO is for automatic detection, SAM2 is for user prompt-based precise segmentation

**Q: When do I need Polygon Avoidance?**
A: When adding additional objects to existing labels or preventing duplicate labeling

**Q: What's the optimal image size for best performance?**
A: Recommended 1024x1024 or smaller, maximum 1280x1280

**Q: What to do if 422 errors keep occurring?**
A: Model is busy, retry after 5-10 seconds

### **Known Issues**

1. **Large Image Processing**: Memory shortage possible with 2K+ images
2. **Concurrent Requests**: Queue waiting occurs with simultaneous requests
3. **Cache Size**: Cache capacity increases with prolonged use

### **Contact**

- **Issues**: GitHub Issues
- **Documentation**: This README.md file
- **Performance**: Check log files and metrics

---

**Last Updated**: 2025-07-22  
**API Version**: v0.03  
**SAM2 Model**: sam2.1_hiera_large