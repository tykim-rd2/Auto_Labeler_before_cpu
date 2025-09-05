import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
import math

class SAM2MaskIntegrator:
    """
    SAM2로 생성된 새 마스크를 기존 마스크들과 통합하는 클래스
    - 기존 마스크 우선 정책
    - 겹치는 부분은 기존 마스크 경계 사용
    - 다양한 겹침 패턴 처리
    """
    
    def __init__(self, debug=False):
        self.debug = debug
        self.existing_masks = []
        self.mask_metadata = {}
        
    def add_existing_mask(self, mask_polygon, mask_id=None, priority=0):
        """기존 마스크 추가"""
        if mask_id is None:
            mask_id = len(self.existing_masks)
        
        self.existing_masks.append(mask_polygon)
        self.mask_metadata[mask_id] = {
            'priority': priority,
            'timestamp': len(self.existing_masks)
        }
        
    def find_line_intersection(self, p1, p2, p3, p4):
        """두 선분의 교차점 찾기"""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4
        
        denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
        if abs(denom) < 1e-10:
            return None
        
        t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
        u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom
        
        if 0 <= t <= 1 and 0 <= u <= 1:
            x = x1 + t*(x2-x1)
            y = y1 + t*(y2-y1)
            return [int(round(x)), int(round(y))]
        return None
    
    def is_point_inside_polygon(self, point, polygon):
        """점이 다각형 내부에 있는지 확인"""
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def compute_polygon_area(self, polygon):
        """다각형 면적 계산 (Shoelace formula)"""
        n = len(polygon)
        area = 0
        for i in range(n):
            j = (i + 1) % n
            area += polygon[i][0] * polygon[j][1]
            area -= polygon[j][0] * polygon[i][1]
        return abs(area) / 2.0
    
    def find_all_intersections(self, new_mask, existing_mask):
        """두 마스크 간 모든 교차점 찾기"""
        intersections = []
        
        for i in range(len(new_mask)):
            p1 = new_mask[i]
            p2 = new_mask[(i + 1) % len(new_mask)]
            
            for j in range(len(existing_mask)):
                p3 = existing_mask[j]
                p4 = existing_mask[(j + 1) % len(existing_mask)]
                
                inter = self.find_line_intersection(p1, p2, p3, p4)
                if inter:
                    intersections.append({
                        'point': inter,
                        'new_seg': i,
                        'exist_seg': j
                    })
        
        return intersections
    
    def classify_overlap_type(self, new_mask, existing_masks):
        """겹침 유형 분류"""
        overlap_info = {
            'type': 'none',
            'overlapping_masks': [],
            'coverage': 0
        }
        
        # 새 마스크의 중심점
        center = [sum(p[0] for p in new_mask) / len(new_mask),
                 sum(p[1] for p in new_mask) / len(new_mask)]
        
        # 각 기존 마스크와의 관계 파악
        for idx, exist_mask in enumerate(existing_masks):
            intersections = self.find_all_intersections(new_mask, exist_mask)
            
            if intersections:
                overlap_info['overlapping_masks'].append({
                    'index': idx,
                    'intersections': intersections,
                    'intersection_count': len(intersections)
                })
        
        # 겹침 유형 결정
        overlap_count = len(overlap_info['overlapping_masks'])
        
        if overlap_count == 0:
            overlap_info['type'] = 'none'
        elif overlap_count == 1:
            # 단일 겹침
            inter_count = overlap_info['overlapping_masks'][0]['intersection_count']
            if inter_count == 2:
                overlap_info['type'] = 'partial_single'
            else:
                overlap_info['type'] = 'complex_single'
        else:
            # 다중 겹침
            if overlap_count <= 4:
                overlap_info['type'] = 'multiple_partial'
            else:
                overlap_info['type'] = 'surrounded'
                
        # 새 마스크가 기존 마스크 내부에 완전히 포함되는지 확인
        for exist_mask in existing_masks:
            if self.is_point_inside_polygon(center, exist_mask):
                all_inside = all(self.is_point_inside_polygon(p, exist_mask) 
                               for p in new_mask[::max(1, len(new_mask)//10)])
                if all_inside:
                    overlap_info['type'] = 'fully_contained'
                    break
        
        return overlap_info
    
    def integrate_new_mask(self, new_mask_polygon):
        """
        새로운 SAM2 마스크를 기존 마스크들과 통합
        
        Returns:
            adjusted_mask: 조정된 마스크 좌표
            integration_info: 통합 정보
        """
        if not self.existing_masks:
            return new_mask_polygon, {'type': 'no_existing_masks'}
        
        # 1. 겹침 유형 분류
        overlap_info = self.classify_overlap_type(new_mask_polygon, self.existing_masks)
        
        if self.debug:
            print(f"겹침 유형: {overlap_info['type']}")
            print(f"겹치는 마스크 수: {len(overlap_info['overlapping_masks'])}")
        
        # 2. 유형별 처리
        if overlap_info['type'] == 'none':
            return new_mask_polygon, overlap_info
        
        elif overlap_info['type'] == 'fully_contained':
            # 완전히 포함된 경우 - 빈 마스크 반환
            return [], overlap_info
        
        elif overlap_info['type'] == 'partial_single':
            # 단일 부분 겹침 - 간단한 경계 조정
            return self.adjust_single_overlap(new_mask_polygon, overlap_info)
        
        elif overlap_info['type'] in ['multiple_partial', 'complex_single']:
            # 복잡한 겹침 - 순차적 조정
            return self.adjust_multiple_overlaps(new_mask_polygon, overlap_info)
        
        elif overlap_info['type'] == 'surrounded':
            # 둘러싸인 경우 - 최소 가시 영역만 유지
            return self.extract_visible_regions(new_mask_polygon, overlap_info)
        
        return new_mask_polygon, overlap_info
    
    def adjust_single_overlap(self, new_mask, overlap_info):
        """단일 겹침 조정"""
        if not overlap_info['overlapping_masks']:
            return new_mask, overlap_info
        
        overlap = overlap_info['overlapping_masks'][0]
        existing_mask = self.existing_masks[overlap['index']]
        intersections = overlap['intersections']
        
        if len(intersections) < 2:
            return new_mask, overlap_info
        
        # 첫 두 교차점 사용
        I1 = intersections[0]['point']
        I2 = intersections[1]['point'] if len(intersections) > 1 else intersections[0]['point']
        
        new_seg1 = intersections[0]['new_seg']
        new_seg2 = intersections[1]['new_seg'] if len(intersections) > 1 else new_seg1
        
        exist_seg1 = intersections[0]['exist_seg']
        exist_seg2 = intersections[1]['exist_seg'] if len(intersections) > 1 else exist_seg1
        
        # 조정된 마스크 구성
        adjusted_mask = []
        
        # 새 마스크의 보이는 부분
        current = 0
        while current <= new_seg1:
            adjusted_mask.append(new_mask[current])
            current += 1
        
        # 교차점 1 추가
        adjusted_mask.append(I1)
        
        # 기존 마스크의 경계 사용
        if exist_seg1 < exist_seg2:
            for i in range(exist_seg1 + 1, exist_seg2 + 1):
                adjusted_mask.append(existing_mask[i])
        else:
            for i in range(exist_seg1 + 1, len(existing_mask)):
                adjusted_mask.append(existing_mask[i])
            for i in range(0, exist_seg2 + 1):
                adjusted_mask.append(existing_mask[i])
        
        # 교차점 2 추가
        adjusted_mask.append(I2)
        
        # 새 마스크의 나머지 부분
        for i in range(new_seg2 + 1, len(new_mask)):
            adjusted_mask.append(new_mask[i])
        
        return adjusted_mask, overlap_info
    
    def adjust_multiple_overlaps(self, new_mask, overlap_info):
        """다중 겹침 조정 - 순차적 처리"""
        adjusted_mask = new_mask.copy()
        
        # 각 겹치는 마스크와 순차적으로 조정
        for overlap in overlap_info['overlapping_masks']:
            existing_mask = self.existing_masks[overlap['index']]
            intersections = overlap['intersections']
            
            if len(intersections) >= 2:
                # 임시 overlap_info 생성
                temp_info = {
                    'overlapping_masks': [overlap]
                }
                adjusted_mask, _ = self.adjust_single_overlap(adjusted_mask, temp_info)
        
        return adjusted_mask, overlap_info
    
    def extract_visible_regions(self, new_mask, overlap_info):
        """가시 영역만 추출"""
        visible_segments = []
        
        for i, point in enumerate(new_mask):
            is_visible = True
            
            # 모든 기존 마스크에 대해 확인
            for existing_mask in self.existing_masks:
                if self.is_point_inside_polygon(point, existing_mask):
                    is_visible = False
                    break
            
            if is_visible:
                visible_segments.append(point)
        
        # 연속된 가시 세그먼트를 연결
        if len(visible_segments) < 3:
            return [], overlap_info
        
        return visible_segments, overlap_info
    
    def batch_process(self, new_masks):
        """여러 새 마스크를 일괄 처리"""
        results = []
        
        for new_mask in new_masks:
            adjusted, info = self.integrate_new_mask(new_mask)
            results.append({
                'original': new_mask,
                'adjusted': adjusted,
                'info': info
            })
            
            # 조정된 마스크를 기존 마스크 리스트에 추가 (옵션)
            if adjusted and len(adjusted) > 2:
                self.add_existing_mask(adjusted)
        
        return results

# 사용 예제
def demo_sam2_integration():
    """SAM2 통합 데모"""
    
    integrator = SAM2MaskIntegrator(debug=True)
    
    # 기존 마스크들 추가 (시나리오별)
    print("=== SAM2 마스크 통합 데모 ===\n")
    
    # 시나리오 1: 네 모서리 원
    existing_circles = [
        create_circle_polygon(250, 250, 40, 24),
        create_circle_polygon(450, 250, 40, 24),
        create_circle_polygon(250, 350, 40, 24),
        create_circle_polygon(450, 350, 40, 24),
    ]
    
    for circle in existing_circles:
        integrator.add_existing_mask(circle)
    
    # 새로운 SAM2 마스크 (중앙 사각형)
    new_sam2_mask = [[250, 250], [450, 250], [450, 350], [250, 350]]
    
    print("시나리오 1: 네 모서리 겹침")
    adjusted_mask, info = integrator.integrate_new_mask(new_sam2_mask)
    print(f"조정 전: {len(new_sam2_mask)}개 점")
    print(f"조정 후: {len(adjusted_mask)}개 점")
    print(f"통합 정보: {info['type']}\n")
    
    # 시각화
    visualize_integration(existing_circles, new_sam2_mask, adjusted_mask, 
                         "sam2_scenario_1.png")
    
    return integrator

def create_circle_polygon(center_x, center_y, radius, num_points=24):
    """원형 다각형 생성"""
    points = []
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        x = int(center_x + radius * math.cos(angle))
        y = int(center_y + radius * math.sin(angle))
        points.append([x, y])
    return points

def visualize_integration(existing_masks, original_new, adjusted_new, filename):
    """통합 결과 시각화"""
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # 기존 마스크들 (파란색)
    for mask in existing_masks:
        cv2.fillPoly(img, [np.array(mask)], (100, 0, 0))
        cv2.polylines(img, [np.array(mask)], True, (255, 0, 0), 2)
    
    # 원본 새 마스크 (회색 점선)
    if original_new:
        cv2.polylines(img, [np.array(original_new)], True, (128, 128, 128), 1)
    
    # 조정된 새 마스크 (초록색)
    if adjusted_new and len(adjusted_new) > 2:
        cv2.polylines(img, [np.array(adjusted_new)], True, (0, 255, 0), 3)
    
    cv2.putText(img, "Blue: Existing masks | Green: Adjusted SAM2 mask", 
               (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(filename, img)
    print(f"시각화 저장: {filename}")

if __name__ == "__main__":
    demo_sam2_integration()