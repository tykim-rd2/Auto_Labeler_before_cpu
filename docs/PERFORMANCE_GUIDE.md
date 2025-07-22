# Auto Labeler Performance Optimization Guide

## Overview

This guide provides performance optimization strategies for the Auto Labeling API (v0.03) across all API versions. Learn how to achieve optimal response times, accuracy, and resource utilization.

## Performance Metrics by API Version

| API Version | Average Response Time | Accuracy | Memory Usage | Throughput |
|-------------|----------------------|----------|--------------|------------|
| **v1** | ~1.2s | 85% mAP | High | 2-3 req/min |
| **v2** | ~0.8s | 87% mAP | Optimized | 4-6 req/min |
| **v3** | ~2.1s | 92% IoU | GPU Intensive | 1-2 req/min |
| **v3 + Avoidance** | ~2.5s | 90% IoU | GPU Intensive | 1-2 req/min |

## General Optimization Strategies

### 1. Image Preprocessing

#### Optimal Image Sizes
```python
# Recommended dimensions for best performance
OPTIMAL_SIZES = {
    "v1/v2": (640, 640),    # YOLO models
    "v3": (1024, 1024)      # SAM2 models
}

# Performance impact by size
IMAGE_SIZE_IMPACT = {
    (320, 320): "Fastest, lower accuracy",
    (640, 640): "Balanced performance/accuracy", 
    (1024, 1024): "Best accuracy, slower",
    (1280, 1280): "Highest accuracy, slowest"
}
```

#### Image Format Optimization
- **Recommended Format**: JPEG with 90-95% quality
- **Color Space**: RGB (avoid RGBA/transparency)
- **Compression**: Use progressive JPEG for large images

### 2. Caching Strategy

#### Image Caching (Built-in)
```python
# Cache performance metrics
CACHE_PERFORMANCE = {
    "hit_rate": "85%+",
    "speed_improvement": "99.5% (2s → 10ms)",
    "storage_limit": "10GB (configurable)",
    "cleanup_threshold": "80% full"
}
```

#### Custom Caching Implementation
```python
import requests
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_inference(image_url, classes_tuple):
    """Cache inference results for repeated requests"""
    return requests.post(endpoint, json={
        "imageUrl": image_url,
        "classes": list(classes_tuple)
    })
```

### 3. Request Optimization

#### Batch Processing Strategy
```python
# Optimal request patterns
BATCH_PATTERNS = {
    "sequential": "Process images one by one (recommended)",
    "parallel": "Avoid - causes queue overflow",
    "delayed": "Add 1-2s delay between requests"
}
```

#### Parameter Tuning
```python
# API v2 optimal parameters
v2_optimal = {
    "minMaskAreaPercentage": 3.0,  # Balance noise vs detail
    "outputFormat": "shapes",       # Faster processing
    "imageWidth": 640,             # Optimal for YOLO
    "imageHeight": 640
}

# API v3 optimal parameters  
v3_optimal = {
    "minMaskAreaPercentage": 5.0,  # Higher for SAM2
    "points": [{"x": center_x, "y": center_y}],  # Single center point
    "avoid_existing_polygons": False  # Only when needed
}
```

## API-Specific Optimizations

### API v1 Optimization

#### Request Pattern
```python
# Optimized v1 request
def optimized_v1_request(image_url, classes):
    payload = {
        "imageUrl": image_url,
        "classes": classes[:5]  # Limit to 5 classes max
    }
    return requests.post("http://localhost:8000/api/v1/inference", json=payload)
```

#### Performance Tips
- Limit class list to 5 most important classes
- Use square images (640x640) when possible
- Avoid concurrent requests

### API v2 Optimization

#### Queue Management
```python
import time
import requests

def optimized_v2_processing(image_list):
    """Process multiple images with optimal queue usage"""
    results = []
    
    for image_url in image_list:
        # Check queue status (429 error handling)
        max_retries = 3
        retry_delay = 1.0
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    "http://localhost:8000/api/v2/image/inference",
                    json={
                        "imageUrl": image_url,
                        "classes": ["tree", "building"],
                        "outputFormat": "shapes",
                        "minMaskAreaPercentage": 3.0
                    }
                )
                response.raise_for_status()
                results.append(response.json())
                break
                
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429:
                    time.sleep(retry_delay * (2 ** attempt))
                    continue
                else:
                    raise
                    
        # Small delay to prevent queue overflow
        time.sleep(0.5)
        
    return results
```

#### Async Processing Alternative
```python
import asyncio
import aiohttp

async def async_v2_processing(session, image_url):
    """Async processing with proper error handling"""
    payload = {
        "imageUrl": image_url,
        "classes": ["tree", "building"],
        "outputFormat": "shapes"
    }
    
    async with session.post(
        "http://localhost:8000/api/v2/image/inference",
        json=payload
    ) as response:
        if response.status == 429:
            await asyncio.sleep(1)
            # Retry logic here
        return await response.json()
```

### API v3 Optimization

#### Prompt Optimization
```python
# Efficient prompt strategies
PROMPT_STRATEGIES = {
    "single_center_point": {
        "points": [{"x": width//2, "y": height//2}],
        "performance": "fastest",
        "accuracy": "good"
    },
    "multiple_points": {
        "points": [
            {"x": width//3, "y": height//3},
            {"x": 2*width//3, "y": 2*height//3}
        ],
        "performance": "slower",
        "accuracy": "better"
    },
    "box_prompt": {
        "boxes": [{"x1": x1, "y1": y1, "x2": x2, "y2": y2}],
        "performance": "moderate",
        "accuracy": "excellent"
    }
}
```

#### GPU Memory Management
```python
import torch

def optimize_gpu_usage():
    """Clear GPU cache between requests"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
# Monitor GPU usage
def check_gpu_memory():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated()
        cached = torch.cuda.memory_reserved()
        return {
            "allocated_mb": allocated / 1024 / 1024,
            "cached_mb": cached / 1024 / 1024
        }
```

#### Polygon Avoidance Optimization
```python
def optimize_polygon_avoidance(existing_shapes):
    """Optimize existing shapes for better performance"""
    # Simplify polygons to reduce computation
    simplified_shapes = []
    
    for shape in existing_shapes:
        points = shape["points"]
        if len(points) > 10:  # Simplify complex polygons
            # Use Douglas-Peucker or similar algorithm
            simplified_points = simplify_polygon(points, epsilon=2.0)
            shape["points"] = simplified_points
        simplified_shapes.append(shape)
    
    return simplified_shapes
```

## Monitoring and Profiling

### Performance Monitoring
```python
import time
import psutil
import json

class PerformanceMonitor:
    def __init__(self):
        self.metrics = []
        
    def start_request(self):
        return {
            "start_time": time.time(),
            "cpu_percent": psutil.cpu_percent(),
            "memory_mb": psutil.virtual_memory().used / 1024 / 1024
        }
        
    def end_request(self, start_metrics, response_size):
        end_time = time.time()
        duration = end_time - start_metrics["start_time"]
        
        metrics = {
            "duration_ms": duration * 1000,
            "cpu_usage": psutil.cpu_percent() - start_metrics["cpu_percent"],
            "memory_delta_mb": (psutil.virtual_memory().used / 1024 / 1024) - start_metrics["memory_mb"],
            "response_size_kb": response_size / 1024,
            "timestamp": end_time
        }
        
        self.metrics.append(metrics)
        return metrics
```

### Load Testing
```python
import concurrent.futures
import time

def load_test_api(endpoint, num_requests=10, concurrency=3):
    """Load test API with controlled concurrency"""
    
    def single_request(request_id):
        start_time = time.time()
        try:
            response = requests.post(endpoint, json=test_payload)
            duration = time.time() - start_time
            return {
                "id": request_id,
                "status": response.status_code,
                "duration": duration,
                "success": True
            }
        except Exception as e:
            return {
                "id": request_id,
                "error": str(e),
                "duration": time.time() - start_time,
                "success": False
            }
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(single_request, i) for i in range(num_requests)]
        results = [future.result() for future in futures]
    
    # Analyze results
    successful = [r for r in results if r["success"]]
    avg_duration = sum(r["duration"] for r in successful) / len(successful)
    success_rate = len(successful) / len(results)
    
    return {
        "success_rate": success_rate,
        "avg_duration": avg_duration,
        "total_requests": num_requests,
        "results": results
    }
```

## Environment Optimization

### Docker Configuration
```dockerfile
# Optimized Dockerfile settings
FROM nvidia/cuda:11.8-runtime-ubuntu20.04

# Optimize Python
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHON_THREAD_POOL_SIZE=4

# Optimize CUDA
ENV CUDA_VISIBLE_DEVICES=0
ENV NVIDIA_VISIBLE_DEVICES=all
ENV CUDNN_DETERMINISTIC=1

# Memory settings
ENV MODEL_CACHE_SIZE=2GB
ENV IMAGE_CACHE_SIZE=10GB
ENV TORCH_CUDNN_V8_API_ENABLED=1
```

### System Configuration
```bash
# System-level optimizations
echo 'vm.swappiness=10' >> /etc/sysctl.conf
echo 'net.core.rmem_max=134217728' >> /etc/sysctl.conf
echo 'net.core.wmem_max=134217728' >> /etc/sysctl.conf

# GPU optimizations
nvidia-smi -pm 1  # Enable persistence mode
nvidia-smi -ac 5001,1590  # Set memory and graphics clocks
```

## Troubleshooting Performance Issues

### Common Performance Problems

#### Slow Response Times
```python
# Diagnostic checklist
def diagnose_slow_response():
    checks = {
        "image_size": "Check if image > 1280x1280",
        "class_count": "Limit classes to < 10",
        "concurrent_requests": "Only 1 request at a time",
        "cache_status": "Verify cache hit rate",
        "gpu_memory": "Check GPU memory usage",
        "network_latency": "Test image download speed"
    }
    return checks
```

#### Memory Issues
```python
def handle_memory_issues():
    solutions = {
        "reduce_batch_size": "Process fewer images simultaneously",
        "clear_cache": "Regular cache cleanup",
        "gpu_memory": "Use torch.cuda.empty_cache()",
        "image_resize": "Resize large images before processing",
        "model_offload": "Offload unused models from GPU"
    }
    return solutions
```

#### Queue Overflows (API v2)
```python
def handle_queue_overflow():
    strategies = {
        "retry_logic": "Implement exponential backoff",
        "request_spacing": "Add delays between requests",
        "monitor_429": "Check for 429 status codes",
        "reduce_concurrency": "Lower parallel request count",
        "increase_queue_size": "Adjust MAX_QUEUE_SIZE if needed"
    }
    return strategies
```

## Best Practices Summary

### DO's ✅
- Use appropriate image sizes for each API version
- Implement proper retry logic with exponential backoff
- Monitor cache hit rates and memory usage
- Process images sequentially rather than in parallel
- Use specific class lists instead of detecting all classes
- Implement proper error handling for all HTTP status codes
- Clear GPU cache between intensive operations

### DON'Ts ❌
- Don't send parallel requests to the same API endpoint
- Don't use images larger than 1280x1280 without resizing
- Don't ignore 429 (Too Many Requests) status codes
- Don't use more than 10 classes in a single request
- Don't skip image format optimization
- Don't forget to implement proper timeout handling
- Don't cache responses without considering memory limits

## Performance Monitoring Metrics

### Key Metrics to Track
```python
PERFORMANCE_KPIs = {
    "response_time_p95": {"target": "<3s", "critical": ">5s"},
    "success_rate": {"target": ">95%", "critical": "<90%"},
    "cache_hit_rate": {"target": ">80%", "critical": "<60%"},
    "gpu_utilization": {"target": "70-90%", "critical": ">95%"},
    "memory_usage": {"target": "<8GB", "critical": ">12GB"},
    "queue_wait_time": {"target": "<1s", "critical": ">5s"}
}
```

## Conclusion

Following this performance guide should help you achieve optimal performance across all API versions. Monitor your specific use case metrics and adjust parameters accordingly. For additional support, consult the individual API documentation:

- [API v1 Documentation](../README.md#api-v1)
- [API v2 Documentation](../src/api/v2/README.md)
- [API v3 Documentation](../src/api/v3/README.md)