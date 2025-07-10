#!/usr/bin/env python3
"""
API 테스트 및 응답 시각화 통합 스크립트
API 요청을 보내고 응답을 받아서 시각화합니다.
"""

import json
import requests
import argparse
import tempfile
import os
from typing import Dict, Any
from visualize_response import ResponseVisualizer


class APITester:
    """API 테스트 및 시각화 클래스"""
    
    def __init__(self, base_url: str = "http://172.16.62.53:8000"):
        self.base_url = base_url.rstrip('/')
        self.visualizer = ResponseVisualizer()
    
    def test_inference_shapes(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """shapes 형식으로 inference API를 테스트합니다."""
        url = f"{self.base_url}/api/v2/image/inference/shapes"
        
        print(f"API 요청 전송 중: {url}")
        print(f"요청 데이터: {json.dumps(request_data, indent=2, ensure_ascii=False)}")
        
        try:
            response = requests.post(
                url,
                json=request_data,
                headers={'Content-Type': 'application/json'},
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            print(f"API 응답 성공: {len(result.get('shapes', []))}개 shape")
            return result
            
        except requests.exceptions.RequestException as e:
            print(f"API 요청 실패: {e}")
            raise
    
    def test_and_visualize(self, request_data: Dict[str, Any], 
                          save_response: bool = False,
                          save_visualization: bool = False,
                          show_visualization: bool = False,  # 서버 환경에서는 기본적으로 False
                          output_dir: str = "test_results") -> Dict[str, Any]:
        """API 테스트를 실행하고 결과를 시각화합니다."""
        
        # 출력 디렉토리 생성
        if save_response or save_visualization:
            os.makedirs(output_dir, exist_ok=True)
        
        # API 요청 및 응답 받기
        response_data = self.test_inference_shapes(request_data)
        
        # 응답 저장
        if save_response:
            response_file = os.path.join(output_dir, "api_response.json")
            with open(response_file, 'w', encoding='utf-8') as f:
                json.dump(response_data, f, indent=2, ensure_ascii=False)
            print(f"응답이 {response_file}에 저장되었습니다.")
        
        # 시각화
        try:
            output_path = None
            if save_visualization:
                output_path = os.path.join(output_dir, "visualization_result.jpg")
            
            self.visualizer.visualize_response(
                response_data,
                show_image=show_visualization,
                save_result=save_visualization,
                output_path=output_path
            )
            
        except Exception as e:
            print(f"시각화 실패: {e}")
            # 시각화 실패해도 응답 데이터는 반환
            pass
        
        return response_data


def load_request_from_file(file_path: str) -> Dict[str, Any]:
    """요청 JSON 파일을 로드합니다."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"파일 로드 실패: {e}")
        raise


def create_sample_request() -> Dict[str, Any]:
    """샘플 요청 데이터를 생성합니다."""
    return {
        "imageId": "image-0",
        "imageUrl": "https://mturk.daedongai-mlops.com/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe09246.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DASIA6JQ445PYOC5Y6GOR%252F20250710%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250710T002246Z%26X-Amz-Expires%3D87000%26X-Amz-Security-Token%3DIQoJb3JpZ2luX2VjEKj%252F%252F%252F%252F%252F%252F%252F%252F%252F%252FwEaCXVzLWVhc3QtMSJIMEYCIQDmlDglNE%252B9TXAQ7onsi45Aqm0t9qDFH2yNCuIyEW%252BC2QIhAKG5AIoBLVP7pMmyjizfzjVnL1%252BSOlJPA3nh%252FlUMd13JKsUFCLH%252F%252F%252F%252F%252F%252F%252F%252F%252F%252FwEQABoMOTgyNTM0Mzg0NjI0IgzOW84OfaShBPYfmNAqmQU09VJyDblkpANOMhH9ja75kTVET1Me1MRYDSCAgxVUfUPHqFy1RcNQvZYfYkUVSiAISDY%252FxqXNlA7QTGvzZvP%252Br1zfbiqB%252Fc4d05tp%252FpvMG62tWPcwRfNdnNEcbH6C%252F5wKqqBo7kmHEm3RxdJ5tBAlf%252FkG0KaxAf5ynHtARsrZvT3C4Tccka2gteOMnclHdPmKVvo6zDJ4zzfypHn88MB%252BCQiErhTM4vSX%252FLzwY03yA21r0YFtbrixSwBR2o8gJC2n%252F6Wd0BCvk%252Bz6V8YY4g%252Btn2rT41LSuawxBNa%252BSGX6drYNMMgqtkP8tZlfYb0fvJpehspB2MEgClyDr2dROZkYTfcpQUJpgQGUHr9erH564zF1AVPJ1OSBi7OhrtBpcirG0AMec2INJN2FjeQaEdqlaspgArE2vO0T3A3cVzjVW%252FeqTqR8Ur1M9zvJj%252BHcPOJdGFYwEt34wgy1sQcXc0WHSonXZQvuU%252BcGY100Y%252FL4ff9LvH5h%252Bfg5fU01etkqenFvKceww05%252Bi%252BQw8B4zlFkXiKmFsxtOv0C1C47BbXbTEoXqyLjHHIfpcNgsabUZBFvGbs%252BYIUZBO8AKeUi8k6eybysa4VHM85z8q%252BlYrl91Nds2qSAjdGM5eSKBJnPmB31ZrcIrxlbME0GYMZkCgoglnOZyTazICYu4RTB1Q5TxP2NsXtQKgVfWTTKS5xhVrofv1hXNjh27HKw5Hi6MjBCQm5yTmqomDZ6iDI8WH0vgoD6qA5DnU%252BNAlF7xi%252FTgb2C%252FrI3MPC7cVsCP2az6f9zPqDh8Gpxua4vxHWfifGBl4SaSdHgVnmBJBVoX45Nkzr78pdFxsPvP%252F8zCp2z8ArtvKvRWJIZzZ9b%252Bxt8vtDIx2INl8LomseTIrTD9grzDBjqwARp6sh5ia8E5vSYpc7ex6PaSNh%252FSM6yYpMmw0DmB7m%252BcZYe8SJdUYPezh6OzQZXukx46CPgjXR%252FNPdRod5YFOV5FKZSo%252FPPcAjDgsGTLjBV%252BheBaibzcU58N3UStmmUv0zGNBovBKWDqNvEEuvl5AU5Ln2%252Bfo2Th7F1b4rTbM0ZUhkGpFhF98tcfLmD%252BJJl%252Fx5DVMcdC9NF2Jz2T6ala6DDQyqaLbnH9IkWxwl6gjcQg%26X-Amz-Signature%3D3f5f68aef8873e76f5660dfdb9a6357e86764db093211bebf644f1a2e1813930%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject",
        "classes": ["tree", "unpaved", "other"],
        "shapes": [],
        "marks": [],
        "imageWidth": 640,
        "imageHeight": 480
    }


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='API 테스트 및 응답 시각화 도구 (서버 환경용)')
    parser.add_argument('--base-url', type=str, default="http://172.16.62.53:8000",
                       help='API 기본 URL')
    parser.add_argument('--request-file', type=str,
                       help='요청 JSON 파일 경로')
    parser.add_argument('--request-json', type=str,
                       help='요청 JSON 문자열')
    parser.add_argument('--save-response', action='store_true',
                       help='API 응답을 파일로 저장')
    parser.add_argument('--save-visualization', action='store_true',
                       help='시각화 결과를 파일로 저장')
    parser.add_argument('--show', action='store_true',
                       help='시각화 표시 (서버 환경에서는 기본적으로 비활성화)')
    parser.add_argument('--output-dir', type=str, default='test_results',
                       help='결과 저장 디렉토리')
    
    args = parser.parse_args()
    
    # 요청 데이터 로드
    if args.request_file:
        request_data = load_request_from_file(args.request_file)
    elif args.request_json:
        request_data = json.loads(args.request_json)
    else:
        # 기본 샘플 요청 사용
        request_data = create_sample_request()
        print("기본 샘플 요청을 사용합니다.")
    
    # API 테스터 생성
    tester = APITester(args.base_url)
    
    try:
        # API 테스트 및 시각화 실행
        response_data = tester.test_and_visualize(
            request_data,
            save_response=args.save_response,
            save_visualization=args.save_visualization,
            show_visualization=args.show,  # 기본적으로 False
            output_dir=args.output_dir
        )
        
        print("테스트가 완료되었습니다.")
        
        # 응답 요약 출력
        shapes_count = len(response_data.get('shapes', []))
        processing_time = response_data.get('processing_times', {})
        total_duration = processing_time.get('total_duration_ms', 0)
        
        print(f"\n=== 응답 요약 ===")
        print(f"총 shapes 수: {shapes_count}")
        print(f"총 처리 시간: {total_duration:.2f}ms")
        
        if 'total_detections' in response_data:
            print(f"총 detection 수: {response_data['total_detections']}")
        
    except Exception as e:
        print(f"테스트 실패: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 