from fastapi import FastAPI
from contextlib import asynccontextmanager
from src.api.v2.endpoints import sample, inference
from src.api.v3.endpoints import sam2_inference
from src.model_loader import load_model, unload_model
from src.core.logging_config import setup_logging
import os
import asyncio
import logging

logger = logging.getLogger(__name__)

# 추론 워커 태스크를 저장할 변수
worker_task = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global worker_task
    # 로그 및 결과 디렉토리 생성
    log_dir = "src/logs"
    results_dir = "src/test_results"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
        
    # 로깅 설정 적용
    setup_logging()
    # Load the ML models
    load_model("yolo")  # YOLO 모델 로드
    load_model("sam2")  # SAM2 모델 로드
    
    # 추론 워커 시작
    logger.info("Starting inference worker...")
    worker_task = asyncio.create_task(inference.inference_worker())
    
    yield
    
    # Clean up the ML models and release the resources
    unload_model()

    # 추론 워커 종료
    if worker_task:
        logger.info("Shutting down inference worker...")
        # 큐에 종료 신호 전송
        await inference.inference_queue.put((None, None))
        try:
            # 워커가 완료될 때까지 최대 5초 대기
            await asyncio.wait_for(worker_task, timeout=5.0)
            logger.info("Inference worker shut down successfully.")
        except asyncio.TimeoutError:
            logger.warning("Inference worker did not shut down gracefully, cancelling.")
            worker_task.cancel()
        except Exception as e:
            logger.error(f"Error during worker shutdown: {e}", exc_info=True)

app = FastAPI(
    title="AutoVision Labeler API",
    description="이미지 분할 자동화를 위한 API",
    version="0.03",
    lifespan=lifespan
)

# v2 라우터
app.include_router(sample.router, prefix="/api/v2", tags=["sample"])
app.include_router(inference.router, prefix="/api/v2", tags=["inference"])

# v3 라우터
app.include_router(sam2_inference.router, prefix="/api/v3", tags=["sam2"])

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

@app.get("/routes")
def list_routes():
    """
    등록된 모든 라우트 목록 반환 (디버깅용)
    """
    routes = []
    for route in app.routes:
        if hasattr(route, 'path') and hasattr(route, 'methods'):
            routes.append({
                "path": route.path,
                "methods": list(route.methods) if route.methods else [],
                "name": getattr(route, 'name', 'unknown')
            })
    return {"routes": routes}
