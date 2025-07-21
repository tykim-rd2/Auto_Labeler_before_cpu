# 캐시 시스템 통합 가이드

## SAM2 Inference 엔드포인트에 캐시 적용

### 기존 코드 vs 캐시 적용 코드

#### Before (기존 코드)
```python
elif input_data.imageUrl:
    # URL 또는 로컬 파일 경로 처리
    import requests
    import os
    
    if os.path.isabs(input_data.imageUrl) or os.path.exists(input_data.imageUrl):
        # 로컬 파일 처리
        img = Image.open(input_data.imageUrl)
        img = img.convert('RGB')
        image = np.array(img)
    else:
        # URL인 경우 - 매번 다운로드
        response = requests.get(input_data.imageUrl, verify=False, timeout=60)
        response.raise_for_status()
        image_array = np.frombuffer(response.content, np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```

#### After (캐시 적용 코드)
```python
elif input_data.imageUrl:
    import os
    
    if os.path.isabs(input_data.imageUrl) or os.path.exists(input_data.imageUrl):
        # 로컬 파일 처리 (변경 없음)
        from PIL import Image
        img = Image.open(input_data.imageUrl)
        img = img.convert('RGB')
        image = np.array(img)
    else:
        # URL인 경우 - 캐시 시스템 사용
        from src.utils.image_cache import image_cache
        image, cache_hit = image_cache.get_image(input_data.imageUrl)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image from URL")
        
        # 캐시 히트 로깅
        if cache_hit:
            logger.info(f"Cache hit for URL: {input_data.imageUrl}")
        else:
            logger.info(f"Downloaded and cached URL: {input_data.imageUrl}")
```

### 적용 방법

#### 1. Import 추가
```python
# sam2_inference.py 상단에 추가
from src.utils.image_cache import image_cache
```

#### 2. 이미지 처리 로직 수정
위의 After 코드로 교체

#### 3. Docker 볼륨 마운트 (선택사항)
```yaml
# docker-compose.yml
services:
  api:
    volumes:
      - ./cache:/app/cache  # 캐시 영구 보존
```

### 예상 성능 개선

| 시나리오 | 개선 전 | 개선 후 | 성능 향상 |
|----------|---------|---------|-----------|
| 첫 번째 요청 | 2초 | 2초 | 0% |
| 두 번째 요청 (같은 이미지) | 2초 | 10ms | 99.5% |
| 10번 반복 요청 | 20초 | 2.1초 | 89.5% |

### 모니터링

캐시 성능 모니터링을 위한 엔드포인트 추가:

```python
@router.get("/cache/stats")
async def get_cache_stats():
    """캐시 통계 정보 반환"""
    from src.utils.image_cache import image_cache
    return image_cache.get_stats()
```

이를 통해 캐시 히트율과 성능을 실시간으로 모니터링할 수 있습니다.