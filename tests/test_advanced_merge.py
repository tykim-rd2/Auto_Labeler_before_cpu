#!/usr/bin/env python3
"""
Advanced Merge API 테스트 및 시각화 스크립트
새로운 고급 마스크 병합 기능을 테스트하고 결과를 시각화합니다.
"""

import json
import requests
import argparse
import cv2
import numpy as np
import os
import tempfile
import base64
from typing import Dict, Any, List, Tuple
from visualize_response import ResponseVisualizer


class AdvancedMergeTester:
    """Advanced Merge API 테스트 및 시각화 클래스"""
    
    def __init__(self, base_url: str = "http://172.16.62.23:8000"):
        self.base_url = base_url.rstrip('/')
        self.visualizer = ResponseVisualizer()
        
        # 레이어별 색상 정의
        self.layer_colors = {
            'existing': (0, 255, 0),      # 녹색 - 기존 polygon
            'new_inference': (255, 0, 0), # 빨간색 - 새 inference
            'overlap': (0, 255, 255),     # 노란색 - 겹치는 영역
            'background': (128, 128, 128) # 회색 - 배경
        }
    
    def create_test_scenarios(self, image_url: str) -> List[Dict[str, Any]]:
        """다양한 테스트 시나리오 생성"""
        
        # 기존 polygon 예시 (샘플)
        existing_shapes = [
            {
                "id": "existing_1",
                "type": "polygon",
                "classId": "tree",
                "className": "tree",
                "points": [
                    {"x": 100, "y": 100},
                    {"x": 200, "y": 100},
                    {"x": 200, "y": 200},
                    {"x": 100, "y": 200}
                ]
            },
            {
                "id": "existing_2", 
                "type": "polygon",
                "classId": "building",
                "className": "building",
                "points": [
                    {"x": 300, "y": 150},
                    {"x": 450, "y": 150},
                    {"x": 450, "y": 300},
                    {"x": 300, "y": 300}
                ]
            }
        ]
        
        scenarios = [
            {
                "name": "점이 기존 polygon 내부에 있는 경우 (inference 스킵)",
                "request": {
                    "imageUrl": image_url,
                    "points": [[150, 150]],  # existing_1 내부
                    "classes": ["new_object"],
                    "existingShapes": existing_shapes,
                    "minMaskAreaPercentage": 1.0
                }
            },
            {
                "name": "점이 기존 polygon 외부에 있는 경우 (새 inference)",
                "request": {
                    "imageUrl": image_url,
                    "points": [[500, 400]],  # 완전히 새로운 영역
                    "classes": ["new_object"],
                    "existingShapes": existing_shapes,
                    "minMaskAreaPercentage": 1.0
                }
            },
            {
                "name": "점이 기존 polygon 가장자리 근처 (부분 겹침)",
                "request": {
                    "imageUrl": image_url,
                    "points": [[250, 250]],  # existing_1과 existing_2 사이
                    "classes": ["new_object"],
                    "existingShapes": existing_shapes,
                    "minMaskAreaPercentage": 1.0
                }
            },
            {
                "name": "여러 점 (일부는 기존 내부, 일부는 외부)",
                "request": {
                    "imageUrl": image_url,
                    "points": [[150, 150], [500, 400]],  # 하나는 내부, 하나는 외부
                    "classes": ["mixed_object"],
                    "existingShapes": existing_shapes,
                    "minMaskAreaPercentage": 1.0
                }
            },
            {
                "name": "기존 shapes 없이 순수 inference",
                "request": {
                    "imageUrl": image_url,
                    "points": [[300, 300]],
                    "classes": ["pure_new"],
                    "existingShapes": [],
                    "minMaskAreaPercentage": 1.0
                }
            }
        ]
        
        return scenarios
    
    def test_advanced_merge_api(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """Advanced Merge API 테스트"""
        url = f"{self.base_url}/api/v3/sam/inference/advanced-merge"
        
        print(f"Advanced Merge API 요청 전송: {url}")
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
            print(f"API 응답 성공: {len(result.get('shapes', []))}개 shape 반환")
            
            # 응답 분석
            self._analyze_response(result)
            
            return result
            
        except requests.exceptions.RequestException as e:
            print(f"API 요청 실패: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"응답 내용: {e.response.text}")
            raise
    
    def _analyze_response(self, result: Dict[str, Any]):
        """응답 분석 및 로그 출력"""
        shapes = result.get('shapes', [])
        processing_times = result.get('processing_times', {})
        total_detections = result.get('total_detections', 0)
        
        print(f"\n=== 응답 분석 ===")
        print(f"총 감지된 객체: {total_detections}개")
        print(f"처리 시간: {processing_times.get('total_duration_ms', 0):.1f}ms")
        print(f"Inference 시간: {processing_times.get('inference_ms', 0):.1f}ms")
        
        # Shape별 분석
        existing_count = 0
        new_count = 0
        
        for shape in shapes:
            # shape의 metadata에서 source 정보 확인
            if hasattr(shape, 'metadata') and shape.metadata:
                source = shape.metadata.get('source', 'unknown')
            else:
                # className이나 다른 정보로 추정
                source = 'unknown'
            
            if 'existing' in str(source).lower():
                existing_count += 1
            else:
                new_count += 1
        
        print(f"기존 polygon: {existing_count}개")
        print(f"새 inference polygon: {new_count}개")
        print("="*40)
    
    def visualize_layered_result(self, result: Dict[str, Any], 
                               save_path: str = None) -> np.ndarray:
        """레이어별 결과를 시각화"""
        image_url = result.get('imageUrl', '')
        shapes = result.get('shapes', [])
        
        # 이미지 다운로드
        image = self.visualizer.download_image(image_url)
        
        # 원본 이미지 복사 (여러 레이어 그리기 위해)
        vis_image = image.copy()
        
        # Shape별로 그리기
        for shape in shapes:
            points = []
            for point in shape.get('points', []):
                x = int(point.get('x', 0))
                y = int(point.get('y', 0))
                points.append([x, y])
            
            if len(points) < 3:
                continue
            
            # Source 기반으로 색상 결정
            class_name = shape.get('className', 'unknown')
            source = shape.get('metadata', {}).get('source', 'unknown') if hasattr(shape, 'metadata') else 'unknown'
            
            if 'existing' in str(source).lower():
                color = self.layer_colors['existing']
                label = f"기존: {class_name}"
            else:
                color = self.layer_colors['new_inference']
                label = f"새로운: {class_name}"
            
            # Polygon 그리기
            points_array = np.array(points, dtype=np.int32)
            cv2.fillPoly(vis_image, [points_array], color, alpha=0.3)
            cv2.polylines(vis_image, [points_array], True, color, 3)
            
            # 라벨 추가
            if len(points) > 0:
                center_x = int(np.mean([p[0] for p in points]))
                center_y = int(np.mean([p[1] for p in points]))
                cv2.putText(vis_image, label, (center_x-50, center_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 범례 추가
        self._add_legend(vis_image)
        
        # 저장
        if save_path:
            cv2.imwrite(save_path, vis_image)
            print(f"시각화 결과 저장: {save_path}")
        
        return vis_image
    
    def _add_legend(self, image: np.ndarray):
        """범례 추가"""
        legend_items = [
            ("기존 Polygon", self.layer_colors['existing']),
            ("새 Inference", self.layer_colors['new_inference'])
        ]
        
        y_start = 30
        for i, (label, color) in enumerate(legend_items):
            y = y_start + i * 30
            # 색상 박스
            cv2.rectangle(image, (10, y-10), (30, y+10), color, -1)
            # 텍스트
            cv2.putText(image, label, (40, y+5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def run_comprehensive_test(self, image_url: str, output_dir: str = "advanced_merge_results"):
        """포괄적인 테스트 실행"""
        
        # 출력 디렉토리 생성
        os.makedirs(output_dir, exist_ok=True)
        
        scenarios = self.create_test_scenarios(image_url)
        
        print(f"\n{'='*60}")
        print(f"Advanced Merge API 포괄적 테스트 시작")
        print(f"총 {len(scenarios)}개 시나리오 테스트")
        print(f"출력 디렉토리: {output_dir}")
        print(f"{'='*60}\n")
        
        results = []
        
        for i, scenario in enumerate(scenarios, 1):
            print(f"\n[테스트 {i}/{len(scenarios)}] {scenario['name']}")
            print("-" * 50)
            
            try:
                # API 테스트
                result = self.test_advanced_merge_api(scenario['request'])
                
                # 시각화
                vis_path = os.path.join(output_dir, f"scenario_{i:02d}_{scenario['name'].replace(' ', '_').replace('(', '').replace(')', '')}.jpg")
                self.visualize_layered_result(result, vis_path)
                
                # 결과 저장
                result_path = os.path.join(output_dir, f"scenario_{i:02d}_response.json")
                with open(result_path, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                
                results.append({
                    'scenario': scenario['name'],
                    'success': True,
                    'shapes_count': len(result.get('shapes', [])),
                    'processing_time': result.get('processing_times', {}).get('total_duration_ms', 0)
                })
                
            except Exception as e:
                print(f"테스트 실패: {e}")
                results.append({
                    'scenario': scenario['name'],
                    'success': False,
                    'error': str(e)
                })
        
        # 종합 결과 출력
        self._print_summary(results, output_dir)
    
    def _print_summary(self, results: List[Dict], output_dir: str):
        """테스트 결과 요약"""
        print(f"\n{'='*60}")
        print("테스트 결과 요약")
        print(f"{'='*60}")
        
        success_count = sum(1 for r in results if r['success'])
        total_count = len(results)
        
        print(f"성공: {success_count}/{total_count}")
        print(f"실패: {total_count - success_count}/{total_count}")
        
        print(f"\n상세 결과:")
        for i, result in enumerate(results, 1):
            status = "✅" if result['success'] else "❌"
            print(f"{i:2d}. {status} {result['scenario']}")
            if result['success']:
                print(f"    - Shapes: {result['shapes_count']}개")
                print(f"    - 처리시간: {result['processing_time']:.1f}ms")
            else:
                print(f"    - 에러: {result['error']}")
        
        print(f"\n모든 결과가 '{output_dir}' 디렉토리에 저장되었습니다.")


def main():
    parser = argparse.ArgumentParser(description="Advanced Merge API 테스트 및 시각화")
    parser.add_argument("--image-url", required=True, help="테스트할 이미지 URL")
    parser.add_argument("--base-url", default="http://172.16.62.23:8000", help="API 베이스 URL")
    parser.add_argument("--output-dir", default="advanced_merge_results", help="출력 디렉토리")
    parser.add_argument("--scenario", type=int, help="특정 시나리오만 테스트 (1-5)")
    
    args = parser.parse_args()
    
    tester = AdvancedMergeTester(args.base_url)
    
    if args.scenario:
        # 특정 시나리오만 테스트
        scenarios = tester.create_test_scenarios(args.image_url)
        if 1 <= args.scenario <= len(scenarios):
            scenario = scenarios[args.scenario - 1]
            print(f"시나리오 {args.scenario} 테스트: {scenario['name']}")
            
            result = tester.test_advanced_merge_api(scenario['request'])
            
            os.makedirs(args.output_dir, exist_ok=True)
            vis_path = os.path.join(args.output_dir, f"scenario_{args.scenario}_result.jpg")
            tester.visualize_layered_result(result, vis_path)
        else:
            print(f"잘못된 시나리오 번호: {args.scenario} (1-{len(scenarios)})")
    else:
        # 전체 테스트
        tester.run_comprehensive_test(args.image_url, args.output_dir)


if __name__ == "__main__":
    main()
