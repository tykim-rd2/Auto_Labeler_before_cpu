#!/usr/bin/env python3
"""
Test overlap detection between different class labelings
Tests our intended behavior: A class labeling + B class labeling should not overlap
"""

import json
import cv2
import numpy as np
import requests
from typing import Dict, List, Any, Tuple
import sys
import os

def load_json(file_path: str) -> Dict[str, Any]:
    """Load JSON response data"""
    with open(file_path, 'r') as f:
        return json.load(f)

def download_image(image_url: str) -> np.ndarray:
    """Download image from URL"""
    try:
        print(f"📥 Downloading image: {image_url}")
        response = requests.get(image_url, timeout=30)
        response.raise_for_status()
        image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        print(f"   Image size: {image.shape}")
        return image
    except Exception as e:
        print(f"❌ Failed to download image: {e}")
        # Create a dummy image for testing
        return np.zeros((480, 640, 3), dtype=np.uint8)

def extract_polygons(shapes: List[Dict[str, Any]]) -> List[Tuple[str, np.ndarray]]:
    """Extract polygon points from shapes data"""
    polygons = []
    
    for shape in shapes:
        if shape.get('type') == 'polygon' and 'points' in shape:
            class_name = shape.get('className', 'unknown')
            points = []
            for point in shape['points']:
                points.append([int(point['x']), int(point['y'])])
            
            if len(points) >= 3:  # Valid polygon needs at least 3 points
                points_array = np.array(points, dtype=np.int32)
                polygons.append((class_name, points_array))
    
    return polygons

def check_polygon_overlap(poly1: np.ndarray, poly2: np.ndarray, image_shape: Tuple[int, int]) -> Dict[str, Any]:
    """Check if two polygons overlap and calculate overlap metrics"""
    h, w = image_shape
    
    # Create masks for each polygon
    mask1 = np.zeros((h, w), dtype=np.uint8)
    mask2 = np.zeros((h, w), dtype=np.uint8)
    
    cv2.fillPoly(mask1, [poly1], 255)
    cv2.fillPoly(mask2, [poly2], 255)
    
    # Calculate areas
    area1 = np.sum(mask1 > 0)
    area2 = np.sum(mask2 > 0)
    
    # Calculate overlap
    overlap_mask = cv2.bitwise_and(mask1, mask2)
    overlap_area = np.sum(overlap_mask > 0)
    
    # Calculate union
    union_mask = cv2.bitwise_or(mask1, mask2)
    union_area = np.sum(union_mask > 0)
    
    # Calculate metrics
    overlap_percentage = (overlap_area / union_area * 100) if union_area > 0 else 0
    iou = overlap_area / union_area if union_area > 0 else 0
    
    return {
        'overlap_area': int(overlap_area),
        'area1': int(area1),
        'area2': int(area2),
        'union_area': int(union_area),
        'overlap_percentage': float(overlap_percentage),
        'iou': float(iou),
        'has_overlap': overlap_area > 0
    }

def visualize_overlap_analysis(image: np.ndarray, polygons_a: List[Tuple[str, np.ndarray]], 
                             polygons_b: List[Tuple[str, np.ndarray]], overlaps: List[Dict[str, Any]], 
                             output_path: str) -> None:
    """Create visualization showing overlap analysis"""
    
    h, w = image.shape[:2]
    
    # Create visualization panels
    result = image.copy()
    
    # Color mapping
    colors = {
        'tree': (0, 255, 0),      # Green
        'object': (255, 0, 0),    # Blue  
        'person': (0, 0, 255),    # Red
        'default': (255, 255, 0)  # Yellow
    }
    
    # Draw Class A polygons
    for class_name, points in polygons_a:
        color = colors.get(class_name, colors['default'])
        
        # Semi-transparent fill
        overlay = result.copy()
        cv2.fillPoly(overlay, [points], color)
        result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
        
        # Border
        cv2.polylines(result, [points], True, (255, 255, 255), 3)
        
        # Label
        center = np.mean(points, axis=0).astype(int)
        cv2.putText(result, f"A:{class_name}", tuple(center-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Draw Class B polygons  
    for class_name, points in polygons_b:
        color = colors.get(class_name, colors['default'])
        
        # Semi-transparent fill
        overlay = result.copy()
        cv2.fillPoly(overlay, [points], color)
        result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
        
        # Border (dashed effect by drawing multiple lines)
        cv2.polylines(result, [points], True, (0, 255, 255), 3)
        
        # Label
        center = np.mean(points, axis=0).astype(int)
        cv2.putText(result, f"B:{class_name}", tuple(center+20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    # Highlight overlaps if any
    if overlaps and any(o['has_overlap'] for o in overlaps):
        # Draw overlap warning
        cv2.putText(result, "⚠️ OVERLAP DETECTED!", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        
        # Draw overlap regions in red
        for i, overlap in enumerate(overlaps):
            if overlap['has_overlap']:
                cv2.putText(result, f"Overlap {i+1}: {overlap['overlap_percentage']:.1f}%", 
                          (10, 90 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    else:
        cv2.putText(result, "✅ NO OVERLAP - CLASSES SEPARATED", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Create comparison layout
    comparison = np.zeros((h, w * 2, 3), dtype=np.uint8)
    comparison[:, :w] = image
    comparison[:, w:] = result
    
    # Add titles
    cv2.putText(comparison, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "Class Overlap Analysis", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Draw separator
    cv2.line(comparison, (w, 0), (w, h), (255, 255, 255), 2)
    
    # Save result
    cv2.imwrite(output_path, comparison)
    print(f"   💾 Visualization saved: {output_path}")

def test_class_separation(scenario_name: str, class_a_file: str, class_b_file: str) -> bool:
    """Test if classes are properly separated (no overlap)"""
    
    print(f"\n🧪 Testing scenario: {scenario_name}")
    
    # Load data
    data_a = load_json(class_a_file)
    data_b = load_json(class_b_file)
    
    print(f"   📁 Class A: {len(data_a.get('shapes', []))} shapes")
    print(f"   📁 Class B: {len(data_b.get('shapes', []))} shapes")
    
    # Download image
    image_url = data_a.get('imageUrl') or data_b.get('imageUrl')
    image = download_image(image_url)
    
    # Extract polygons
    polygons_a = extract_polygons(data_a.get('shapes', []))
    polygons_b = extract_polygons(data_b.get('shapes', []))
    
    print(f"   🔺 Valid polygons A: {len(polygons_a)}")
    print(f"   🔺 Valid polygons B: {len(polygons_b)}")
    
    # Check for overlaps
    overlaps = []
    total_overlap_area = 0
    
    for i, (class_a, poly_a) in enumerate(polygons_a):
        for j, (class_b, poly_b) in enumerate(polygons_b):
            overlap_info = check_polygon_overlap(poly_a, poly_b, image.shape[:2])
            
            if overlap_info['has_overlap']:
                overlap_info.update({
                    'class_a': class_a,
                    'class_b': class_b,
                    'poly_a_index': i,
                    'poly_b_index': j
                })
                overlaps.append(overlap_info)
                total_overlap_area += overlap_info['overlap_area']
    
    # Generate visualization
    viz_dir = f"./multi_class_test_results/{scenario_name}/visualizations"
    os.makedirs(viz_dir, exist_ok=True)
    viz_path = f"{viz_dir}/overlap_analysis.jpg"
    
    visualize_overlap_analysis(image, polygons_a, polygons_b, overlaps, viz_path)
    
    # Report results
    if overlaps:
        print(f"   ❌ {len(overlaps)} overlaps detected!")
        for i, overlap in enumerate(overlaps):
            print(f"      Overlap {i+1}: {overlap['class_a']} ↔ {overlap['class_b']}")
            print(f"         Area: {overlap['overlap_area']} pixels ({overlap['overlap_percentage']:.1f}%)")
            print(f"         IoU: {overlap['iou']:.3f}")
        print(f"   📊 Total overlap area: {total_overlap_area} pixels")
        return False
    else:
        print(f"   ✅ No overlaps detected - classes properly separated!")
        return True

def main():
    """Run multi-class separation tests"""
    
    print("🎯 Multi-Class Labeling Separation Test")
    print("Testing: A클래스 라벨링 후 B클래스 테스트 - 겹쳐지면 안돼")
    print("=" * 60)
    
    # Test scenarios
    scenarios = [
        {
            "name": "non_overlapping",
            "description": "Non-overlapping classes (should PASS)",
            "class_a": "./multi_class_test_results/non_overlapping/class_a/tree_result.json",
            "class_b": "./multi_class_test_results/non_overlapping/class_b/object_result.json"
        },
        {
            "name": "overlapping", 
            "description": "Overlapping classes (should FAIL)",
            "class_a": "./multi_class_test_results/overlapping/class_a/tree_result.json",
            "class_b": "./multi_class_test_results/overlapping/class_b/object_result.json"
        }
    ]
    
    results = []
    
    for scenario in scenarios:
        print(f"\n📋 {scenario['description']}")
        
        # Check if files exist
        if not os.path.exists(scenario['class_a']) or not os.path.exists(scenario['class_b']):
            print(f"   ❌ Missing test files for {scenario['name']}")
            results.append(False)
            continue
        
        # Run test
        passed = test_class_separation(scenario['name'], scenario['class_a'], scenario['class_b'])
        results.append(passed)
    
    # Final report
    print("\n" + "=" * 60)
    print("📊 FINAL TEST REPORT")
    print("=" * 60)
    
    for i, scenario in enumerate(scenarios):
        status = "✅ PASS" if results[i] else "❌ FAIL"
        print(f"{status} {scenario['description']}")
    
    total_passed = sum(results)
    total_tests = len(results)
    
    print(f"\n🏆 Overall: {total_passed}/{total_tests} tests passed")
    
    if total_passed == total_tests:
        print("✅ All tests passed - Class separation working as intended!")
        return 0
    else:
        print("❌ Some tests failed - Class overlap detected!")
        return 1

if __name__ == "__main__":
    sys.exit(main())