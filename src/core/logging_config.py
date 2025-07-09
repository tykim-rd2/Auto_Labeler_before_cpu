import logging
import sys
from logging.handlers import RotatingFileHandler
from datetime import datetime
from src.model_loader import get_model_name

class ModelNameFilter(logging.Filter):
    """로그 레코드에 모델 이름을 추가하는 필터"""
    def filter(self, record):
        record.model_name = get_model_name()
        return True

def setup_logging():
    """
    애플리케이션 로깅을 설정합니다.
    - INFO 레벨 이상의 로그는 콘솔에 출력합니다.
    - DEBUG 레벨 이상의 로그는 `logs/YYYY-MM-DD_app.log` 파일에 저장합니다.
    - 로그 메시지에 모델명이 포함됩니다.
    """
    # 로그 포맷에 모델명 추가
    log_formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] [%(model_name)s] [%(name)s] - %(message)s"
    )
    
    # 루트 로거 설정
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # 기존 핸들러 제거 (재설정 시 중복 방지)
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # 콘솔 핸들러 설정
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(log_formatter)
    console_handler.setLevel(logging.INFO)
    console_handler.addFilter(ModelNameFilter()) # 필터 추가
    root_logger.addHandler(console_handler)

    # 날짜 기반 파일 핸들러 설정
    log_filename = f"src/logs/{datetime.now().strftime('%Y-%m-%d')}_app.log"
    file_handler = RotatingFileHandler(
        log_filename, maxBytes=10 * 1024 * 1024, backupCount=5
    )
    file_handler.setFormatter(log_formatter)
    file_handler.setLevel(logging.DEBUG)
    file_handler.addFilter(ModelNameFilter()) # 필터 추가
    root_logger.addHandler(file_handler)

    # 라이브러리 로그 레벨 조정
    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    logging.getLogger("fastapi").setLevel(logging.INFO)
    logging.getLogger("ultralytics").setLevel(logging.INFO) 