import cv2
import numpy as np
import math

def make_zero_pad_image(image_w, image_h):
    """3채널(BGR) 이미지 생성"""
    return np.zeros((image_h, image_w, 3), dtype=np.uint8)

def create_circle_polygon(center_x, center_y, radius, num_points=24):
    """원형 다각형 좌표 생성"""
    points = []
    for i in range(num_points):
        angle = 2 * math.pi * i / num_points
        x = int(center_x + radius * math.cos(angle))
        y = int(center_y + radius * math.sin(angle))
        points.append([x, y])
    return points

def find_line_intersection(p1, p2, p3, p4):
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

def find_polygon_intersections(poly_a, poly_b):
    """두 다각형의 외곽선 교차점 찾기"""
    intersections = []
    intersection_info = []  # (poly_a_segment, poly_b_segment)
    
    for i in range(len(poly_a)):
        p1 = poly_a[i]
        p2 = poly_a[(i + 1) % len(poly_a)]
        
        for j in range(len(poly_b)):
            p3 = poly_b[j]
            p4 = poly_b[(j + 1) % len(poly_b)]
            
            intersection = find_line_intersection(p1, p2, p3, p4)
            if intersection:
                intersections.append(intersection)
                intersection_info.append((i, j))
    
    # 중복 제거
    unique_intersections = []
    unique_info = []
    for idx, point in enumerate(intersections):
        is_duplicate = False
        for existing in unique_intersections:
            if abs(point[0] - existing[0]) <= 1.0 and abs(point[1] - existing[1]) <= 1.0:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_intersections.append(point)
            unique_info.append(intersection_info[idx])
    
    return unique_intersections, unique_info

def extract_polygon_segment(polygon, start_idx, end_idx, include_start=True, include_end=True):
    """다각형에서 start_idx부터 end_idx까지의 점들을 추출 (순방향)"""
    segment = []
    
    if start_idx == end_idx:
        if include_start:
            segment.append(polygon[start_idx])
        return segment
    
    current = start_idx
    while True:
        if current == start_idx and include_start:
            segment.append(polygon[current])
        elif current != start_idx and current != end_idx:
            segment.append(polygon[current])
        elif current == end_idx:
            if include_end:
                segment.append(polygon[current])
            break
            
        current = (current + 1) % len(polygon)
        
        # 무한 루프 방지
        if len(segment) > len(polygon):
            break
    
    return segment

def create_merged_polygon_simple(poly_a, poly_b):
    """단순하고 깔끔한 병합 알고리즘"""
    
    # 1. 교차점 찾기
    intersections, info = find_polygon_intersections(poly_a, poly_b)
    
    if len(intersections) != 2:
        print(f"교차점이 2개가 아님: {len(intersections)}개")
        return poly_a  # 병합 실패시 poly_a 반환
    
    I1, I2 = intersections[0], intersections[1]
    seg_info_1, seg_info_2 = info[0], info[1]
    
    print(f"교차점 I1: {I1} (A segment {seg_info_1[0]}, B segment {seg_info_1[1]})")
    print(f"교차점 I2: {I2} (A segment {seg_info_2[0]}, B segment {seg_info_2[1]})")
    
    # 2. poly_a에서 I1 -> I2 구간 추출 (더 짧은 경로)
    # 교차점이 위치한 segment 다음 점부터 시작
    start_a = (seg_info_1[0] + 1) % len(poly_a)
    end_a = seg_info_2[0]
    
    # 두 경로 중 짧은 것 선택
    path_a_forward = extract_polygon_segment(poly_a, start_a, end_a, True, True)
    
    # 역방향 경로
    path_a_backward = []
    current = start_a
    while current != (end_a + 1) % len(poly_a):
        current = (current - 1) % len(poly_a)
        path_a_backward.append(poly_a[current])
    
    # 더 짧은 경로 선택
    if len(path_a_forward) <= len(path_a_backward):
        extracted_from_a = path_a_forward
        print(f"A에서 정방향 경로 선택: {len(extracted_from_a)}개 점")
    else:
        extracted_from_a = path_a_backward
        print(f"A에서 역방향 경로 선택: {len(extracted_from_a)}개 점")
    
    # 3. poly_b에서 I2 -> I1 구간 추출 (더 긴 경로, 겹치지 않는 부분)
    start_b = (seg_info_2[1] + 1) % len(poly_b)
    end_b = seg_info_1[1]
    
    # 두 경로 중 긴 것 선택 (겹치지 않는 부분)
    path_b_forward = extract_polygon_segment(poly_b, start_b, end_b, True, True)
    
    # 역방향 경로
    path_b_backward = []
    current = start_b
    while current != (end_b + 1) % len(poly_b):
        current = (current - 1) % len(poly_b)
        path_b_backward.append(poly_b[current])
    
    # 더 긴 경로 선택 (겹치지 않는 부분)
    if len(path_b_forward) >= len(path_b_backward):
        remaining_from_b = path_b_forward
        print(f"B에서 정방향 경로 선택 (겹치지 않는 부분): {len(remaining_from_b)}개 점")
    else:
        remaining_from_b = path_b_backward
        print(f"B에서 역방향 경로 선택 (겹치지 않는 부분): {len(remaining_from_b)}개 점")
    
    # 4. 최종 병합 (중복 없이)
    merged = []
    
    # I1 추가
    merged.append(I1)
    
    # A에서 추출한 부분 추가
    for point in extracted_from_a:
        # 거리 체크로 중복 방지
        if not merged or (abs(point[0] - merged[-1][0]) > 1 or abs(point[1] - merged[-1][1]) > 1):
            merged.append(point)
    
    # I2 추가 (중복 체크)
    if not merged or (abs(I2[0] - merged[-1][0]) > 1 or abs(I2[1] - merged[-1][1]) > 1):
        merged.append(I2)
    
    # B에서 추출한 부분 추가
    for point in remaining_from_b:
        # 거리 체크로 중복 방지
        if not merged or (abs(point[0] - merged[-1][0]) > 1 or abs(point[1] - merged[-1][1]) > 1):
            merged.append(point)
    
    # 마지막 점이 첫 점(I1)과 너무 가까우면 제거 (폐곡선 완성)
    if len(merged) > 2:
        last = merged[-1]
        first = merged[0]
        if abs(last[0] - first[0]) <= 1 and abs(last[1] - first[1]) <= 1:
            merged.pop()
    
    print(f"최종 병합된 다각형: {len(merged)}개 점")
    
    # 디버깅: extracted_coords 구조 확인
    print(f"\n[디버깅] extracted_from_a 구조:")
    print(f"  - 시작점: {extracted_from_a[0] if extracted_from_a else 'None'}")
    print(f"  - 끝점: {extracted_from_a[-1] if extracted_from_a else 'None'}")
    print(f"  - 총 {len(extracted_from_a)}개 점")
    
    return merged

# 메인 실행 코드
def main():
    # 이미지 크기 설정
    image_w = 640
    image_h = 480
    
    # 원형과 사각형 다각형 생성
    circle = create_circle_polygon(150, 150, 50, 24)
    square = [[200, 150], [250, 150], [250, 250], [150, 250]]
    
    print(f"원형 다각형: {len(circle)}개 점")
    print(f"사각형 다각형: {len(square)}개 점")
    
    # 병합 다각형 생성
    merged_polygon = create_merged_polygon_simple(circle, square)

    print(merged_polygon)
    
    # 시각화
    vis_image = make_zero_pad_image(image_w, image_h)
    
    # 원본 다각형들 (회색 얇은 선)
    cv2.polylines(vis_image, [np.array(circle)], True, (128, 128, 128), 1)
    cv2.polylines(vis_image, [np.array(square)], True, (128, 128, 128), 1)
    
    # 병합된 다각형 (초록색 굵은 선)
    if len(merged_polygon) > 2:
        cv2.polylines(vis_image, [np.array(merged_polygon)], True, (0, 255, 0), 3)
    
    # 병합된 다각형 점들과 순서 표시
    for i, point in enumerate(merged_polygon):
        # 점 표시
        cv2.circle(vis_image, tuple(point), 3, (0, 255, 0), -1)
        
        # 순서 번호 표시 (모든 점에 표시하여 순서 확인)
        cv2.putText(vis_image, f"{i}", (point[0]+5, point[1]-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    
    # 교차점 특별 표시
    intersections, _ = find_polygon_intersections(circle, square)
    for i, point in enumerate(intersections):
        cv2.circle(vis_image, tuple(point), 8, (0, 255, 255), -1)
        cv2.putText(vis_image, f"I{i+1}", (point[0]+10, point[1]+10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # 텍스트 정보
    cv2.putText(vis_image, "Gray: Original polygons", (50, 50),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 1)
    cv2.putText(vis_image, f"Green: Merged polygon ({len(merged_polygon)} points)", (50, 80),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    cv2.putText(vis_image, "Yellow: Intersection points", (50, 110),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
    cv2.putText(vis_image, "White numbers: Point order", (50, 140),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # 이미지 저장
    cv2.imwrite("clean_merged_polygon_debug.png", vis_image)
    print("\n✓ 병합 다각형 생성 완료: 'clean_merged_polygon_debug.png' 저장")
    
    return merged_polygon

if __name__ == "__main__":
    result = main()