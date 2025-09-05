"""
Image processing utilities for SAM2 inference
"""
import base64
import io
import os
import numpy as np
from PIL import Image
from fastapi import HTTPException
from src.utils.image_cache import image_cache
import logging
from urllib import parse

logger = logging.getLogger(__name__)


def base64_to_image(base64_str: str) -> np.ndarray:
    """Base64 문자열을 이미지로 변환"""
    try:
        img_data = base64.b64decode(base64_str)
        img = Image.open(io.BytesIO(img_data))
        img = img.convert('RGB')
        return np.array(img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image format: {str(e)}")


def load_image_from_url_or_path(image_url: str) -> tuple[np.ndarray, str]:
    """URL 또는 로컬 파일 경로에서 이미지 로드"""
    if "/api/proxy?url=" in image_url:
        try:
            s3_url = parse.unquote(image_url.split("/api/proxy?url=")[1])
            logger.info(f"Converting proxy URL to direct S3 URL: {s3_url}")
            image_url = s3_url
        except Exception as e:
            logger.warning(f"Failed to convert proxy URL: {e}")
    elif not image_url.startswith(('http://', 'https://', '/')):
        image_url = f"https://mturk.daedongai-mlops.com/{image_url}"
        logger.info(f"Added base URL. Final URL: {image_url}")

    # 로컬 파일 경로인지 확인
    if os.path.isabs(image_url) or os.path.exists(image_url):
        logger.info(f"Loading image from local file: {image_url}")
        if not os.path.exists(image_url):
            raise FileNotFoundError(f"Image file not found: {image_url}")
        
        img = Image.open(image_url)
        img = img.convert('RGB')
        image = np.array(img)
        return image, image_url
    else:
        # URL인 경우 - 캐시 시스템 사용
        logger.info(f"Processing image URL: {image_url}")
        image, cache_hit = image_cache.get_image(image_url)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Failed to load image from URL")
        
        # 캐시 히트 로깅
        if cache_hit:
            logger.info(f"Cache hit for URL: {image_url}")
        else:
            logger.info(f"Downloaded and cached URL: {image_url}")
        
        return image, image_url


def validate_image_dimensions(image: np.ndarray, requested_width: int = None, requested_height: int = None) -> tuple[int, int, int, int]:
    """이미지 크기 검증 및 출력 크기 결정"""
    image_height, image_width = image.shape[:2]
    
    # 요청에서 지정한 크기가 있으면 사용, 없으면 실제 이미지 크기 사용
    output_width = requested_width or image_width
    output_height = requested_height or image_height
    
    return image_height, image_width, output_height, output_width
