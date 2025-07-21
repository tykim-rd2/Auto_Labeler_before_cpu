import hashlib
import os
import time
import logging
from pathlib import Path
from typing import Optional, Tuple
import requests
import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

class ImageCache:
    """이미지 캐싱 시스템 - URL에서 다운로드한 이미지를 로컬에 저장하고 재사용"""
    
    def __init__(self, cache_dir: str = None, max_cache_size_gb: float = None):
        # 환경변수에서 설정 읽기
        self.cache_dir = Path(cache_dir or os.getenv("IMAGE_CACHE_DIR", "/app/cache/images"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        cache_size = max_cache_size_gb or float(os.getenv("MAX_CACHE_SIZE_GB", "10.0"))
        self.max_cache_size = cache_size * 1024 * 1024 * 1024  # GB to bytes
        
        # 추가 설정들
        self.max_file_size = float(os.getenv("MAX_FILE_SIZE_MB", "100.0")) * 1024 * 1024  # MB to bytes
        self.cleanup_threshold = float(os.getenv("CACHE_CLEANUP_THRESHOLD", "0.8"))
        self.download_timeout = int(os.getenv("DOWNLOAD_TIMEOUT", "60"))
        self.enabled = os.getenv("CACHE_ENABLED", "true").lower() == "true"
        self.stats = {
            "hits": 0,
            "misses": 0,
            "downloads": 0,
            "cache_evictions": 0
        }
    
    def _get_url_hash(self, url: str) -> str:
        """URL을 해시값으로 변환하여 파일명으로 사용"""
        return hashlib.md5(url.encode()).hexdigest()
    
    def _get_cache_path(self, url: str) -> Path:
        """캐시 파일 경로 생성"""
        url_hash = self._get_url_hash(url)
        # 확장자 추출 (없으면 .jpg 기본값)
        ext = url.split('.')[-1].lower() if '.' in url.split('/')[-1] else 'jpg'
        if ext not in ['jpg', 'jpeg', 'png', 'webp', 'bmp']:
            ext = 'jpg'
        return self.cache_dir / f"{url_hash}.{ext}"
    
    def _get_cache_size(self) -> int:
        """현재 캐시 디렉토리 크기 계산"""
        total_size = 0
        for file_path in self.cache_dir.rglob('*'):
            if file_path.is_file():
                total_size += file_path.stat().st_size
        return total_size
    
    def _cleanup_old_files(self):
        """캐시 크기가 초과되면 오래된 파일들 삭제"""
        current_size = self._get_cache_size()
        if current_size <= self.max_cache_size:
            return
        
        # 접근 시간 기준으로 정렬하여 오래된 파일부터 삭제
        files = list(self.cache_dir.rglob('*'))
        files = [f for f in files if f.is_file()]
        files.sort(key=lambda x: x.stat().st_atime)
        
        for file_path in files:
            try:
                file_size = file_path.stat().st_size
                file_path.unlink()
                current_size -= file_size
                self.stats["cache_evictions"] += 1
                logger.info(f"Deleted cached file: {file_path}")
                
                if current_size <= self.max_cache_size * self.cleanup_threshold:
                    break
            except Exception as e:
                logger.warning(f"Failed to delete cache file {file_path}: {e}")
    
    def _download_image(self, url: str, cache_path: Path) -> bool:
        """URL에서 이미지 다운로드하여 캐시에 저장"""
        try:
            logger.info(f"Downloading image from URL: {url}")
            response = requests.get(url, verify=False, timeout=self.download_timeout, stream=True)
            response.raise_for_status()
            
            # 파일 크기 체크
            content_length = response.headers.get('content-length')
            if content_length and int(content_length) > self.max_file_size:
                logger.warning(f"Image too large: {content_length} bytes (max: {self.max_file_size} bytes)")
                return False
            
            # 임시 파일에 저장 후 이동 (원자적 연산)
            temp_path = cache_path.with_suffix('.tmp')
            with open(temp_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            # 이미지 유효성 검증
            try:
                img = Image.open(temp_path)
                img.verify()  # 이미지 파일 유효성 검사
                temp_path.rename(cache_path)
                self.stats["downloads"] += 1
                logger.info(f"Image downloaded and cached: {cache_path}")
                return True
            except Exception as e:
                logger.warning(f"Invalid image file from {url}: {e}")
                temp_path.unlink()
                return False
                
        except Exception as e:
            logger.error(f"Failed to download image from {url}: {e}")
            return False
    
    def get_image(self, url: str) -> Tuple[Optional[np.ndarray], bool]:
        """
        URL에서 이미지 가져오기 (캐시 우선, 없으면 다운로드)
        
        Returns:
            Tuple[Optional[np.ndarray], bool]: (이미지 배열, 캐시 히트 여부)
        """
        # 캐시가 비활성화된 경우 직접 다운로드
        if not self.enabled:
            try:
                logger.info(f"Cache disabled, loading image directly from URL: {url}")
                response = requests.get(url, verify=False, timeout=self.download_timeout)
                response.raise_for_status()
                image_array = np.frombuffer(response.content, np.uint8)
                image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                return image, False
            except Exception as e:
                logger.error(f"Failed to load image from URL {url}: {e}")
                return None, False
        cache_path = self._get_cache_path(url)
        
        # 캐시에 있는지 확인
        if cache_path.exists():
            try:
                # 파일 접근 시간 업데이트 (LRU 캐시를 위해)
                cache_path.touch()
                
                # PIL로 이미지 로드
                img = Image.open(cache_path)
                img = img.convert('RGB')
                image = np.array(img)
                
                self.stats["hits"] += 1
                logger.info(f"Cache hit for URL: {url}")
                return image, True
                
            except Exception as e:
                logger.warning(f"Failed to load cached image {cache_path}: {e}")
                # 손상된 캐시 파일 삭제
                try:
                    cache_path.unlink()
                except:
                    pass
        
        # 캐시 미스 - 다운로드 시도
        self.stats["misses"] += 1
        
        # 캐시 크기 정리
        self._cleanup_old_files()
        
        # 이미지 다운로드
        if self._download_image(url, cache_path):
            try:
                img = Image.open(cache_path)
                img = img.convert('RGB')
                image = np.array(img)
                logger.info(f"Downloaded and loaded image from URL: {url}")
                return image, False
            except Exception as e:
                logger.error(f"Failed to load downloaded image: {e}")
                return None, False
        else:
            # 다운로드 실패시 직접 메모리에서 처리
            try:
                logger.info(f"Fallback: Loading image directly from URL: {url}")
                response = requests.get(url, verify=False, timeout=self.download_timeout)
                response.raise_for_status()
                image_array = np.frombuffer(response.content, np.uint8)
                image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                return image, False
            except Exception as e:
                logger.error(f"Failed to load image from URL {url}: {e}")
                return None, False
    
    def get_stats(self) -> dict:
        """캐시 통계 정보 반환"""
        total_requests = self.stats["hits"] + self.stats["misses"]
        hit_rate = (self.stats["hits"] / total_requests * 100) if total_requests > 0 else 0
        
        return {
            **self.stats,
            "hit_rate_percent": round(hit_rate, 2),
            "cache_size_mb": round(self._get_cache_size() / (1024 * 1024), 2),
            "cached_files": len(list(self.cache_dir.glob('*')))
        }
    
    def clear_cache(self):
        """캐시 전체 삭제"""
        import shutil
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = {"hits": 0, "misses": 0, "downloads": 0, "cache_evictions": 0}
        logger.info("Image cache cleared")

# 글로벌 캐시 인스턴스
image_cache = ImageCache()