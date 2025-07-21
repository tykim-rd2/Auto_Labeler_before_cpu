"""캐시 설정 관리"""
import os
from dataclasses import dataclass

@dataclass
class CacheConfig:
    """이미지 캐싱 설정"""
    
    # 캐시 디렉토리
    cache_dir: str = os.getenv("IMAGE_CACHE_DIR", "/app/cache/images")
    
    # 최대 캐시 크기 (GB)
    max_cache_size_gb: float = float(os.getenv("MAX_CACHE_SIZE_GB", "10.0"))
    
    # 개별 파일 최대 크기 (MB)
    max_file_size_mb: float = float(os.getenv("MAX_FILE_SIZE_MB", "100.0"))
    
    # 캐시 정리 임계값 (캐시 크기의 퍼센트)
    cleanup_threshold: float = float(os.getenv("CACHE_CLEANUP_THRESHOLD", "0.8"))
    
    # 다운로드 타임아웃 (초)
    download_timeout: int = int(os.getenv("DOWNLOAD_TIMEOUT", "60"))
    
    # 캐시 활성화 여부
    enabled: bool = os.getenv("CACHE_ENABLED", "true").lower() == "true"

# 글로벌 설정 인스턴스
cache_config = CacheConfig()