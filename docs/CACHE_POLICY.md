# 이미지 캐시 유지 정책

## 개요

Auto_Labeler는 URL에서 다운로드한 이미지를 로컬에 캐싱하여 네트워크 리소스를 절약하고 응답 성능을 향상시킵니다.

## 📋 캐시 정책 상세

### 기본 설정

| 항목 | 기본값 | 설명 |
|------|--------|------|
| **캐시 디렉토리** | `/app/cache/images` | 이미지 캐시 저장 위치 |
| **최대 캐시 크기** | `10GB` | 전체 캐시 크기 제한 |
| **개별 파일 크기 제한** | `100MB` | 단일 이미지 파일 최대 크기 |
| **정리 임계값** | `80%` | 캐시 정리 시 남길 용량 비율 |
| **다운로드 타임아웃** | `60초` | URL 다운로드 제한 시간 |

### 유지 기간

#### 🔄 LRU (Least Recently Used) 기반 관리
- **무제한 보관**: 캐시 크기 제한 내에서 영구 보관
- **자동 정리**: 캐시 크기가 10GB 초과 시 LRU 알고리즘으로 정리
- **접근 시간 갱신**: 캐시 파일 사용 시마다 최신 접근 시간으로 업데이트

#### 📊 실제 유지 기간 예시

**시나리오 1: 일반적인 사용**
```
- 일일 이미지 처리: 100개 (평균 5MB)
- 일일 캐시 증가: 500MB
- 예상 유지 기간: 약 20일
```

**시나리오 2: 대용량 사용**
```
- 일일 이미지 처리: 200개 (평균 20MB)
- 일일 캐시 증가: 4GB
- 예상 유지 기간: 약 2.5일
```

### 정리 메커니즘

#### 🧹 자동 정리 프로세스

1. **트리거 조건**: 캐시 크기가 설정 한도(10GB) 초과
2. **정리 기준**: 파일 접근 시간(atime) 기준 오래된 순서
3. **정리 범위**: 전체 캐시 크기의 80%까지 감소
4. **보호 대상**: 최근 사용된 파일들 우선 보호

#### 🔄 정리 알고리즘
```python
if current_cache_size > max_cache_size:
    # 1. 모든 캐시 파일을 접근 시간 순으로 정렬
    files.sort(key=lambda x: x.stat().st_atime)
    
    # 2. 오래된 파일부터 삭제
    for old_file in files:
        delete(old_file)
        if current_size <= max_cache_size * 0.8:
            break
```

## ⚙️ 환경변수 설정

### Docker Compose 설정
```yaml
services:
  api:
    environment:
      - IMAGE_CACHE_DIR=/app/cache/images
      - MAX_CACHE_SIZE_GB=10.0
      - MAX_FILE_SIZE_MB=100.0
      - CACHE_CLEANUP_THRESHOLD=0.8
      - DOWNLOAD_TIMEOUT=60
      - CACHE_ENABLED=true
    volumes:
      - ./cache:/app/cache  # 영구 보존을 위한 볼륨 마운트
```

### 환경별 권장 설정

#### 🔧 개발 환경
```bash
MAX_CACHE_SIZE_GB=5.0
MAX_FILE_SIZE_MB=50.0
CACHE_CLEANUP_THRESHOLD=0.7
```

#### 🚀 운영 환경
```bash
MAX_CACHE_SIZE_GB=20.0
MAX_FILE_SIZE_MB=200.0
CACHE_CLEANUP_THRESHOLD=0.8
```

#### 💾 대용량 처리 환경
```bash
MAX_CACHE_SIZE_GB=50.0
MAX_FILE_SIZE_MB=500.0
CACHE_CLEANUP_THRESHOLD=0.9
```

## 📈 성능 효과

### 캐시 히트 시 성능 향상

| 시나리오 | 캐시 없음 | 캐시 있음 | 성능 향상 |
|----------|-----------|-----------|-----------|
| 5MB 이미지 재요청 | 2초 | 10ms | **99.5%** |
| 20MB 이미지 재요청 | 8초 | 20ms | **99.7%** |
| 동일 이미지 10회 요청 | 20초 | 2.1초 | **89.5%** |

### 리소스 절약 효과

- **네트워크 대역폭**: 반복 요청 시 90%+ 절약
- **외부 서버 부하**: 다운로드 요청 횟수 대폭 감소
- **응답 시간**: 캐시 히트 시 10-100배 빨라짐

## 🔍 모니터링 및 관리

### 캐시 통계 확인

캐시 시스템은 다음 통계를 제공합니다:

```python
stats = image_cache.get_stats()
{
    "hits": 150,              # 캐시 히트 횟수
    "misses": 25,             # 캐시 미스 횟수
    "downloads": 25,          # 다운로드 성공 횟수
    "cache_evictions": 5,     # 정리로 삭제된 파일 수
    "hit_rate_percent": 85.7, # 캐시 히트율
    "cache_size_mb": 2048.5,  # 현재 캐시 크기(MB)
    "cached_files": 180       # 캐시된 파일 개수
}
```

### 수동 관리 명령

#### 캐시 완전 정리
```python
from src.utils.image_cache import image_cache
image_cache.clear_cache()
```

#### 캐시 상태 확인
```python
stats = image_cache.get_stats()
print(f"캐시 히트율: {stats['hit_rate_percent']}%")
print(f"캐시 크기: {stats['cache_size_mb']}MB")
```

## 🛡️ 안전성 및 신뢰성

### 데이터 무결성 보장

- **원자적 쓰기**: 임시 파일을 통한 안전한 저장
- **유효성 검증**: 다운로드 후 이미지 파일 검증
- **손상 파일 처리**: 자동 감지 및 재다운로드

### 오류 처리

- **다운로드 실패**: 메모리 직접 처리로 fallback
- **캐시 오류**: 손상된 파일 자동 삭제 후 재다운로드
- **디스크 공간 부족**: 자동 정리 및 경고 로그

### 보안 고려사항

- **파일명 해싱**: URL을 MD5 해시로 변환하여 파일명 충돌 방지
- **확장자 검증**: 지원하는 이미지 형식만 허용
- **크기 제한**: 개별 파일 및 전체 캐시 크기 제한

## 🚀 향후 개선 계획

### 단기 개선 사항
- [ ] 캐시 워밍업 기능 (자주 사용되는 이미지 사전 캐싱)
- [ ] 압축 캐시 옵션 (저장 공간 절약)
- [ ] 만료 시간 기반 정리 (TTL 지원)

### 장기 개선 사항
- [ ] 분산 캐시 지원 (Redis/Memcached)
- [ ] 캐시 통계 모니터링 대시보드
- [ ] 스마트 예측 캐싱 (AI 기반 사용 패턴 분석)

---

## 📞 문의 및 지원

캐시 정책 관련 문의사항이나 성능 이슈가 있을 경우, 시스템 로그를 확인하고 캐시 통계를 첨부하여 문의해 주세요.