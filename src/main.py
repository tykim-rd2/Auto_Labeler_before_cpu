from fastapi import FastAPI
from contextlib import asynccontextmanager
from src.api.v1.endpoints import sample, image
from src.model_loader import load_model, unload_model

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model
    load_model()
    yield
    # Clean up the ML model and release the resources
    unload_model()

app = FastAPI(
    title="AutoVision Labeler API",
    description="이미지 분할 자동화를 위한 API",
    version="0.1.0",
    lifespan=lifespan
)

app.include_router(sample.router, prefix="/api/v1", tags=["sample"])
app.include_router(image.router, prefix="/api/v1", tags=["image"])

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
