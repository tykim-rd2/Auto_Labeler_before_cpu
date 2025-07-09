from fastapi import FastAPI
from contextlib import asynccontextmanager
from src.api.v2.endpoints import sample, inference
from src.model_loader import load_model, unload_model
from src.core.logging_config import setup_logging
import os

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 로그 및 결과 디렉토리 생성
    log_dir = "src/logs"
    results_dir = "src/test_results"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    # 로깅 설정 적용
    setup_logging()
    # Load the ML model
    load_model()
    yield
    # Clean up the ML model and release the resources
    unload_model()

app = FastAPI(
    title="AutoVision Labeler API",
    description="이미지 분할 자동화를 위한 API",
    version="0.02",
    lifespan=lifespan
)

app.include_router(sample.router, prefix="/api/v2", tags=["sample"])
app.include_router(inference.router, prefix="/api/v2", tags=["inference"])

@app.get("/")
def read_root():
    """
    루트 엔드포인트. 서비스 상태를 확인하는 데 사용됩니다.
    """
    return {"message": "Welcome to AutoVision Labeler API"}

@app.get("/health")
def health_check():
    """
    헬스 체크 엔드포인트.
    """
    return {"status": "ok"}
