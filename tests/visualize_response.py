#!/usr/bin/env python3
"""
API 응답 시각화 도구
API 응답 JSON에서 이미지를 다운로드하고 shapes 데이터를 기반으로 polygon을 그려서 결과를 시각화합니다.
GUI 없는 서버 환경에서도 작동합니다.
"""

import json
import cv2
import numpy as np
import requests
from typing import Dict, List, Any, Tuple
import os
import tempfile
from urllib.parse import urlparse
import argparse


class ResponseVisualizer:
    """API 응답을 시각화하는 클래스"""
    
    def __init__(self):
        self.colors = {
            'tree': (0, 255, 0),      # 녹색
            'unpaved': (255, 0, 0),   # 빨간색
            'other': (0, 0, 255),     # 파란색
            'default': (255, 255, 0)  # 노란색 (기본값)
        }
    
    def download_image(self, image_url: str) -> np.ndarray:
        """이미지 URL에서 이미지를 다운로드합니다."""
        try:
            print(f"이미지 다운로드 중: {image_url}")
            response = requests.get(image_url, timeout=30)
            response.raise_for_status()
            
            # 이미지 데이터를 numpy 배열로 변환
            image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
            image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
            
            if image is None:
                raise ValueError("이미지를 로드할 수 없습니다.")
            
            print(f"이미지 다운로드 완료: {image.shape}")
            return image
            
        except Exception as e:
            print(f"이미지 다운로드 실패: {e}")
            raise
    
    def parse_shapes(self, shapes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """shapes 데이터를 파싱합니다."""
        parsed_shapes = []
        
        for shape in shapes:
            if shape.get('type') == 'polygon' and 'points' in shape:
                points = []
                for point in shape['points']:
                    x, y = point['x'], point['y']
                    points.append([x, y])
                
                parsed_shapes.append({
                    'class_name': shape.get('className', 'unknown'),
                    'class_id': shape.get('classId', 'unknown'),
                    'points': np.array(points, dtype=np.int32),
                    'is_closed': shape.get('isClosed', True),
                    'metadata': shape.get('metadata', {})
                })
        
        return parsed_shapes
    
    def draw_polygons_cv2(self, image: np.ndarray, shapes: List[Dict[str, Any]]) -> np.ndarray:
        """OpenCV를 사용하여 polygon을 그립니다."""
        result_image = image.copy()
        
        for shape in shapes:
            class_name = shape['class_name']
            points = shape['points']
            is_closed = shape['is_closed']
            
            # 색상 선택
            color = self.colors.get(class_name, self.colors['default'])
            color_bgr = (color[2], color[1], color[0])  # RGB to BGR
            
            # polygon 그리기
            if is_closed:
                cv2.fillPoly(result_image, [points], color_bgr)
                cv2.polylines(result_image, [points], True, (255, 255, 255), 2)
            else:
                cv2.polylines(result_image, [points], False, color_bgr, 2)
            
            # 클래스명 표시
            if len(points) > 0:
                center_x = int(np.mean(points[:, 0]))
                center_y = int(np.mean(points[:, 1]))
                cv2.putText(result_image, class_name, (center_x, center_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return result_image
    
    def create_comparison_image(self, original_image: np.ndarray, result_image: np.ndarray) -> np.ndarray:
        """원본과 결과 이미지를 나란히 배치한 비교 이미지를 생성합니다."""
        h, w = original_image.shape[:2]
        
        # 두 이미지를 나란히 배치할 캔버스 생성
        comparison_image = np.zeros((h, w * 2, 3), dtype=np.uint8)
        
        # 원본 이미지 배치
        comparison_image[:, :w] = original_image
        
        # 결과 이미지 배치
        comparison_image[:, w:] = result_image
        
        # 구분선 그리기
        cv2.line(comparison_image, (w, 0), (w, h), (255, 255, 255), 2)
        
        # 제목 추가
        cv2.putText(comparison_image, "Original", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(comparison_image, "Result", (w + 10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        return comparison_image
    
    def visualize_response(self, response_data: Dict[str, Any], 
                          show_image: bool = True, 
                          save_result: bool = False,
                          output_path: str = None) -> np.ndarray:
        """API 응답을 시각화합니다."""
        
        # 응답 데이터 검증
        if 'imageUrl' not in response_data:
            raise ValueError("응답에 imageUrl이 없습니다.")
        
        if 'shapes' not in response_data:
            print("경고: shapes 데이터가 없습니다.")
            shapes = []
        else:
            shapes = self.parse_shapes(response_data['shapes'])
        
        # 이미지 다운로드
        image = self.download_image(response_data['imageUrl'])
        
        # polygon 그리기
        result_image = self.draw_polygons_cv2(image, shapes)
        
        # 결과 출력
        print(f"총 {len(shapes)}개의 shape를 그렸습니다.")
        for i, shape in enumerate(shapes):
            print(f"  {i+1}. {shape['class_name']}: {len(shape['points'])}개 포인트")
        
        # 비교 이미지 생성
        comparison_image = self.create_comparison_image(image, result_image)
        
        # 결과 저장
        if save_result:
            if output_path is None:
                output_path = "visualization_result.jpg"
            
            # 비교 이미지 저장
            cv2.imwrite(output_path, comparison_image)
            print(f"비교 이미지가 {output_path}에 저장되었습니다.")
            
            # 결과만 저장
            result_only_path = output_path.replace('.jpg', '_result_only.jpg')
            cv2.imwrite(result_only_path, result_image)
            print(f"결과 이미지가 {result_only_path}에 저장되었습니다.")
        
        return result_image


def load_response_from_file(file_path: str) -> Dict[str, Any]:
    """JSON 파일에서 응답 데이터를 로드합니다."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"파일 로드 실패: {e}")
        raise


def main():
    """메인 함수"""
    parser = argparse.ArgumentParser(description='API 응답 시각화 도구 (서버 환경용)')
    parser.add_argument('--response-file', type=str, 
                       help='응답 JSON 파일 경로')
    parser.add_argument('--response-json', type=str,
                       help='응답 JSON 문자열')
    parser.add_argument('--save', action='store_true',
                       help='결과 이미지 저장')
    parser.add_argument('--output', type=str, default='visualization_result.jpg',
                       help='저장할 파일 경로')
    
    args = parser.parse_args()
    
    # 응답 데이터 로드
    if args.response_file:
        response_data = load_response_from_file(args.response_file)
    elif args.response_json:
        response_data = json.loads(args.response_json)
    else:
        # 기본 테스트 파일 사용
        response_data = load_response_from_file('../data/0710_apt_sample_response_v2.json')
    
    # 시각화 실행
    visualizer = ResponseVisualizer()
    try:
        result = visualizer.visualize_response(
            response_data,
            show_image=False,  # 서버 환경에서는 기본적으로 비활성화
            save_result=args.save,
            output_path=args.output
        )
        print("시각화가 완료되었습니다.")
        
    except Exception as e:
        print(f"시각화 실패: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 