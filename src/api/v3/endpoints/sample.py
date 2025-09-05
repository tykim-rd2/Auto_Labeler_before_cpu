import json
import logging
from pathlib import Path
from fastapi import APIRouter
from ..schemas.sample import SampleResponse

router = APIRouter()
logger = logging.getLogger(__name__)

@router.get("/sample", response_model=SampleResponse)
def get_sample_data():
    """
    Returns the content of the api_sample.json file.
    """
    # Request 로깅
    logger.info("🔍 === Sample Data Request ===")
    logger.info("Request: GET /api/v3/sample (no body)")
    logger.info("===============================")
    print("🔍 === Sample Data Request ===")
    print("Request: GET /api/v3/sample (no body)")
    print("===============================")
    
    logger.info("Received sample data request")
    # data/api_sample.json 파일의 절대 경로를 계산합니다.
    # 이 파일의 위치는 이 코드 파일(endpoints/sample.py)을 기준으로 합니다.
    # ../../../data/api_sample.json
    data_file_path = Path("data") / "api_sample.json"
    with open(data_file_path, "r") as f:
        data = json.load(f)
    return data 