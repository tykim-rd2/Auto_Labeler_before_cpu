#!/usr/bin/env python3
"""
레이어별 마스크 시각화 도구
Advanced Merge API 결과에서 레이어별 마스크를 생성하고 시각화합니다.
"""

import json
import cv2
import numpy as np
import argparse
import os
from typing import Dict, List, Any, Tuple
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap


class LayeredMaskVisualizer:
    """레이어별 마스크 시각화 클래스"""
    
    def __init__(self):
        # 레이어별 색상 및 값 정의
        self.layer_config = {
            'background': {'value': 0, 'color': [0, 0, 0], 'name': '배경'},
            'existing': {'value': 1, 'color': [0, 255, 0], 'name': '기존 Polygon'},
            'new_inference': {'value': 2, 'color': [255, 0, 0], 'name': '새 Inference'},
            'overlap': {'value': 3, 'color': [255, 255, 0], 'name': '겹침 영역'}
        }
        
        # matplotlib 컬러맵 생성
        colors = [config['color'] for config in self.layer_config.values()]
        self.colormap = ListedColormap(np.array(colors) / 255.0)
    
    def create_layered_mask_from_response(self, response_data: Dict[str, Any], 
                                        image_width: int, image_height: int) -> np.ndarray:
        """
        API 응답으로부터 레이어별 마스크 생성
        사용자가 요청한 로직: 기존=1, 새로운=2로 구분
        """
        # 초기화: 모든 픽셀을 배경(0)으로 설정
        layered_mask = np.zeros((image_height, image_width), dtype=np.uint8)
        
        shapes = response_data.get('shapes', [])
        
        for shape in shapes:
            points = []
            for point in shape.get('points', []):
                x = int(point.get('x', 0))
                y = int(point.get('y', 0))
                points.append([x, y])
            
            if len(points) < 3:
                continue
            
            # Shape 출처 확인
            class_name = shape.get('className', '')
            shape_id = shape.get('id', '')
            
            # 기존 polygon인지 새 inference인지 판단
            # (실제로는 API 응답에서 source 정보를 포함해야 함)
            is_existing = self._is_existing_shape(shape, class_name, shape_id)
            
            # 레이어 값 설정
            layer_value = self.layer_config['existing']['value'] if is_existing else self.layer_config['new_inference']['value']
            
            # Polygon 그리기
            points_array = np.array(points, dtype=np.int32)
            cv2.fillPoly(layered_mask, [points_array], layer_value)
        
        return layered_mask
    
    def _is_existing_shape(self, shape: Dict, class_name: str, shape_id: str) -> bool:
        """Shape가 기존 polygon인지 판단하는 휴리스틱"""
        # 실제로는 API 응답에 source 정보가 포함되어야 함
        # 임시로 ID나 className으로 판단
        
        if 'existing' in shape_id.lower():
            return True
        if 'existing' in class_name.lower():
            return True
        
        # 특정 클래스들을 기존으로 간주 (테스트용)
        existing_classes = ['tree', 'building', 'road', 'water']
        if class_name.lower() in existing_classes:
            return True
        
        return False
    
    def create_comparison_visualization(self, original_image: np.ndarray, 
                                     layered_mask: np.ndarray,
                                     response_data: Dict[str, Any],
                                     save_path: str = None) -> np.ndarray:
        """
        원본 이미지와 레이어별 마스크 비교 시각화
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Advanced Merge API 결과 - 레이어별 마스크 분석', fontsize=16)
        
        # 1. 원본 이미지
        axes[0, 0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('1. 원본 이미지')
        axes[0, 0].axis('off')
        
        # 2. 레이어별 마스크
        im = axes[0, 1].imshow(layered_mask, cmap=self.colormap, vmin=0, vmax=3)
        axes[0, 1].set_title('2. 레이어별 마스크\n(0=배경, 1=기존, 2=새로운)')
        axes[0, 1].axis('off')
        
        # 컬러바 추가
        cbar = plt.colorbar(im, ax=axes[0, 1])
        cbar.set_ticks([0, 1, 2, 3])
        cbar.set_ticklabels(['배경', '기존', '새로운', '겹침'])
        
        # 3. 오버레이 (원본 + 마스크)
        overlay = self._create_overlay(original_image, layered_mask)
        axes[1, 0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title('3. 오버레이 (원본 + 마스크)')
        axes[1, 0].axis('off')
        
        # 4. 통계 및 범례
        self._add_statistics_plot(axes[1, 1], layered_mask, response_data)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"비교 시각화 저장: {save_path}")
        
        # numpy 배열로 변환하여 반환
        fig.canvas.draw()
        result_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        result_image = result_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return result_image
    
    def _create_overlay(self, original_image: np.ndarray, layered_mask: np.ndarray) -> np.ndarray:
        """원본 이미지에 레이어별 마스크 오버레이"""
        overlay = original_image.copy()
        
        # 각 레이어별로 색상 적용
        for layer_name, config in self.layer_config.items():
            if layer_name == 'background':
                continue
            
            layer_pixels = (layered_mask == config['value'])
            if np.any(layer_pixels):
                # 반투명 오버레이
                color = config['color']
                overlay[layer_pixels] = cv2.addWeighted(
                    original_image[layer_pixels], 0.6,
                    np.full_like(original_image[layer_pixels], color), 0.4,
                    0
                )
        
        return overlay
    
    def _add_statistics_plot(self, ax, layered_mask: np.ndarray, response_data: Dict[str, Any]):
        """통계 및 범례 플롯"""
        ax.axis('off')
        
        # 픽셀 수 계산
        total_pixels = layered_mask.size
        background_pixels = np.sum(layered_mask == 0)
        existing_pixels = np.sum(layered_mask == 1)
        new_pixels = np.sum(layered_mask == 2)
        overlap_pixels = np.sum(layered_mask == 3)
        
        # 백분율 계산
        background_pct = background_pixels / total_pixels * 100
        existing_pct = existing_pixels / total_pixels * 100
        new_pct = new_pixels / total_pixels * 100
        overlap_pct = overlap_pixels / total_pixels * 100
        
        # 텍스트 정보
        info_text = f"""
📊 레이어별 통계

🔸 배경: {background_pixels:,}px ({background_pct:.1f}%)
🟢 기존 Polygon: {existing_pixels:,}px ({existing_pct:.1f}%)
🔴 새 Inference: {new_pixels:,}px ({new_pct:.1f}%)
🟡 겹침 영역: {overlap_pixels:,}px ({overlap_pct:.1f}%)

📈 API 응답 정보
• 총 Shapes: {len(response_data.get('shapes', []))}개
• 총 감지: {response_data.get('total_detections', 0)}개
• 처리시간: {response_data.get('processing_times', {}).get('total_duration_ms', 0):.1f}ms

💡 사용자 요청 로직
1. 기존 mask(값=1)와 새 inference(값=2) 구분
2. 겹치는 영역에서 기존 좌표 우선 사용
3. Zero-pad로 레이어 구분하여 polygon 추출
        """
        
        ax.text(0.05, 0.95, info_text, transform=ax.transAxes, fontsize=10,
               verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    def create_individual_layer_masks(self, layered_mask: np.ndarray, 
                                    save_dir: str = None) -> Dict[str, np.ndarray]:
        """각 레이어별로 개별 마스크 생성"""
        individual_masks = {}
        
        for layer_name, config in self.layer_config.items():
            if layer_name == 'background':
                continue
            
            # 해당 레이어만 추출
            layer_mask = (layered_mask == config['value']).astype(np.uint8) * 255
            individual_masks[layer_name] = layer_mask
            
            # 저장
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f"{layer_name}_mask.png")
                cv2.imwrite(save_path, layer_mask)
        
        return individual_masks
    
    def analyze_overlap_regions(self, layered_mask: np.ndarray) -> Dict[str, Any]:
        """겹침 영역 분석"""
        existing_mask = (layered_mask == 1)
        new_mask = (layered_mask == 2)
        
        # 실제 겹침 영역 계산 (이론적으로는 불가능하지만 디버깅용)
        # 실제로는 mask 생성 과정에서 겹침을 감지해야 함
        
        analysis = {
            'existing_area': np.sum(existing_mask),
            'new_area': np.sum(new_mask),
            'total_covered_area': np.sum((existing_mask) | (new_mask)),
            'coverage_ratio': np.sum((existing_mask) | (new_mask)) / layered_mask.size * 100
        }
        
        return analysis


def main():
    parser = argparse.ArgumentParser(description="레이어별 마스크 시각화")
    parser.add_argument("--response-file", required=True, help="API 응답 JSON 파일")
    parser.add_argument("--image-url", help="원본 이미지 URL (다운로드용)")
    parser.add_argument("--image-file", help="로컬 이미지 파일")
    parser.add_argument("--output-dir", default="layered_visualization", help="출력 디렉토리")
    parser.add_argument("--width", type=int, default=800, help="이미지 너비")
    parser.add_argument("--height", type=int, default=600, help="이미지 높이")
    
    args = parser.parse_args()
    
    # 응답 데이터 로드
    with open(args.response_file, 'r', encoding='utf-8') as f:
        response_data = json.load(f)
    
    # 이미지 로드
    if args.image_file:
        original_image = cv2.imread(args.image_file)
    elif args.image_url:
        import requests
        response = requests.get(args.image_url)
        image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        original_image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    else:
        # 더미 이미지 생성
        original_image = np.ones((args.height, args.width, 3), dtype=np.uint8) * 128
    
    # 출력 디렉토리 생성
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 시각화 도구 초기화
    visualizer = LayeredMaskVisualizer()
    
    # 레이어별 마스크 생성
    layered_mask = visualizer.create_layered_mask_from_response(
        response_data, original_image.shape[1], original_image.shape[0]
    )
    
    # 비교 시각화 생성
    comparison_path = os.path.join(args.output_dir, "layered_comparison.png")
    visualizer.create_comparison_visualization(
        original_image, layered_mask, response_data, comparison_path
    )
    
    # 개별 레이어 마스크 저장
    individual_dir = os.path.join(args.output_dir, "individual_layers")
    individual_masks = visualizer.create_individual_layer_masks(layered_mask, individual_dir)
    
    # 겹침 영역 분석
    overlap_analysis = visualizer.analyze_overlap_regions(layered_mask)
    
    # 분석 결과 저장
    analysis_path = os.path.join(args.output_dir, "analysis.json")
    with open(analysis_path, 'w', encoding='utf-8') as f:
        json.dump({
            'overlap_analysis': overlap_analysis,
            'layer_config': visualizer.layer_config,
            'response_summary': {
                'shapes_count': len(response_data.get('shapes', [])),
                'total_detections': response_data.get('total_detections', 0),
                'processing_time': response_data.get('processing_times', {}).get('total_duration_ms', 0)
            }
        }, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 레이어별 시각화 완료!")
    print(f"📁 출력 디렉토리: {args.output_dir}")
    print(f"📊 비교 시각화: {comparison_path}")
    print(f"📋 개별 레이어: {individual_dir}")
    print(f"📈 분석 결과: {analysis_path}")


if __name__ == "__main__":
    main()
