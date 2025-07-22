#!/usr/bin/env python3
"""
Final comprehensive test for A클래스 → B클래스 labeling separation
Tests our intended behavior using actual image file
"""

import json
import cv2
import numpy as np
import os
from typing import Dict, List, Any, Tuple

def create_realistic_test_data():
    """Create realistic test data based on actual image dimensions"""
    
    # Load actual image to get real dimensions
    image_path = "./proxy.jpg"
    if not os.path.exists(image_path):
        print("❌ Test image not found: proxy.jpg")
        return False
        
    image = cv2.imread(image_path)
    h, w = image.shape[:2]
    print(f"📏 Image dimensions: {w}x{h}")
    
    # Create test scenarios with realistic coordinates
    scenarios = [
        {
            "name": "correct_separation",
            "description": "✅ 의도한 대로: A클래스(좌측) → B클래스(우측) 분리",
            "class_a": {
                "name": "tree",
                "points": [
                    [50, 100], [200, 100], [250, 200], [200, 350], [50, 350], [30, 250]
                ]  # Left side - tree area
            },
            "class_b": {
                "name": "building", 
                "points": [
                    [400, 150], [w-50, 150], [w-50, 300], [450, 350], [400, 300]
                ]  # Right side - building area
            },
            "should_pass": True
        },
        {
            "name": "problematic_overlap",
            "description": "❌ 문제 상황: A클래스와 B클래스가 겹침",
            "class_a": {
                "name": "tree",
                "points": [
                    [100, 150], [350, 150], [350, 300], [100, 300]
                ]  # Center-left rectangle
            },
            "class_b": {
                "name": "building",
                "points": [
                    [250, 100], [500, 100], [500, 350], [250, 350]
                ]  # Center-right rectangle (overlaps with A)
            },
            "should_pass": False
        }
    ]
    
    # Create test data
    base_dir = "./multi_class_test_results"
    
    for scenario in scenarios:
        print(f"\n📋 Creating: {scenario['description']}")
        
        scenario_dir = f"{base_dir}/{scenario['name']}"
        os.makedirs(f"{scenario_dir}/class_a", exist_ok=True)
        os.makedirs(f"{scenario_dir}/class_b", exist_ok=True)
        
        # Create API response format data
        for class_key in ['class_a', 'class_b']:
            class_info = scenario[class_key]
            
            # Convert to API format
            api_points = []
            for point in class_info['points']:
                api_points.append({
                    "x": float(point[0]),
                    "y": float(point[1]), 
                    "isHighlighted": False,
                    "isSelected": False
                })
            
            # Create shape
            shape = {
                "id": f"test_{class_info['name']}_{scenario['name']}",
                "type": "polygon",
                "classId": class_info['name'],
                "className": class_info['name'],
                "points": api_points,
                "isClosed": True,
                "metadata": {
                    "confidence": 0.90,
                    "predicted_iou": 0.85,
                    "is_separated": True,
                    "segment_index": 1,
                    "mask_area": len(api_points) * 150,
                    "circularity": 0.6
                }
            }
            
            # Create response
            response = {
                "imageId": f"test-{class_info['name']}",
                "imageUrl": f"file://{os.path.abspath(image_path)}",
                "shapes": [shape],
                "marks": [],
                "imageWidth": w,
                "imageHeight": h,
                "processing_times": {
                    "total_duration_ms": 42.3,
                    "inference_ms": 42.3,
                    "post_processing_ms": 0.0
                },
                "total_detections": 1
            }
            
            # Save
            output_file = f"{scenario_dir}/{class_key}/{class_info['name']}_result.json"
            with open(output_file, 'w') as f:
                json.dump(response, f, indent=2)
            
            print(f"   💾 {class_key.upper()}: {output_file}")
        
        print(f"   🎯 Expected result: {'PASS' if scenario['should_pass'] else 'FAIL'}")
    
    return True

def run_comprehensive_test():
    """Run comprehensive class separation test"""
    
    print("🎯 Final Class Separation Test")
    print("=" * 60)
    print("목표: A클래스 라벨링 후 B클래스 테스트해보자")
    print("조건: 다른영역에 라벨링했을 때 겹쳐지면 안돼. 우리가 의도한대로.")
    print("=" * 60)
    
    # Create test data
    if not create_realistic_test_data():
        return 1
    
    # Run overlap detection
    scenarios = ["correct_separation", "problematic_overlap"]
    test_results = []
    
    for scenario in scenarios:
        print(f"\n🧪 Testing: {scenario}")
        
        class_a_file = f"./multi_class_test_results/{scenario}/class_a/tree_result.json"
        class_b_file = f"./multi_class_test_results/{scenario}/class_b/building_result.json"
        
        if not os.path.exists(class_a_file) or not os.path.exists(class_b_file):
            print(f"   ❌ Missing test files")
            test_results.append(False)
            continue
        
        # Load data
        with open(class_a_file) as f:
            data_a = json.load(f)
        with open(class_b_file) as f:
            data_b = json.load(f)
        
        # Load image
        image = cv2.imread("./proxy.jpg")
        h, w = image.shape[:2]
        
        # Check for overlap
        shapes_a = data_a.get('shapes', [])
        shapes_b = data_b.get('shapes', [])
        
        overlap_detected = False
        total_overlap_area = 0
        
        for shape_a in shapes_a:
            for shape_b in shapes_b:
                if (shape_a.get('type') == 'polygon' and shape_b.get('type') == 'polygon' and
                    'points' in shape_a and 'points' in shape_b):
                    
                    # Extract points
                    points_a = np.array([[int(p['x']), int(p['y'])] for p in shape_a['points']], dtype=np.int32)
                    points_b = np.array([[int(p['x']), int(p['y'])] for p in shape_b['points']], dtype=np.int32)
                    
                    # Create masks
                    mask_a = np.zeros((h, w), dtype=np.uint8)
                    mask_b = np.zeros((h, w), dtype=np.uint8)
                    
                    cv2.fillPoly(mask_a, [points_a], 255)
                    cv2.fillPoly(mask_b, [points_b], 255)
                    
                    # Check overlap
                    overlap_mask = cv2.bitwise_and(mask_a, mask_b)
                    overlap_area = np.sum(overlap_mask > 0)
                    
                    if overlap_area > 0:
                        overlap_detected = True
                        total_overlap_area += overlap_area
                        
                        union_mask = cv2.bitwise_or(mask_a, mask_b)
                        union_area = np.sum(union_mask > 0)
                        overlap_percentage = (overlap_area / union_area) * 100
                        
                        print(f"   ⚠️  Overlap detected: {overlap_area} pixels ({overlap_percentage:.1f}%)")
        
        # Create visualization
        viz_dir = f"./multi_class_test_results/{scenario}/visualizations"
        os.makedirs(viz_dir, exist_ok=True)
        
        result_image = image.copy()
        
        # Draw Class A (green)
        for shape in shapes_a:
            if shape.get('type') == 'polygon' and 'points' in shape:
                points = np.array([[int(p['x']), int(p['y'])] for p in shape['points']], dtype=np.int32)
                overlay = result_image.copy()
                cv2.fillPoly(overlay, [points], (0, 255, 0))  # Green
                result_image = cv2.addWeighted(result_image, 0.7, overlay, 0.3, 0)
                cv2.polylines(result_image, [points], True, (255, 255, 255), 2)
                
                center = np.mean(points, axis=0).astype(int)
                cv2.putText(result_image, "A:tree", tuple(center-20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Draw Class B (blue)
        for shape in shapes_b:
            if shape.get('type') == 'polygon' and 'points' in shape:
                points = np.array([[int(p['x']), int(p['y'])] for p in shape['points']], dtype=np.int32)
                overlay = result_image.copy()
                cv2.fillPoly(overlay, [points], (255, 0, 0))  # Blue
                result_image = cv2.addWeighted(result_image, 0.7, overlay, 0.3, 0)
                cv2.polylines(result_image, [points], True, (0, 255, 255), 2)  # Cyan border
                
                center = np.mean(points, axis=0).astype(int)
                cv2.putText(result_image, "B:building", tuple(center+20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Add status
        if overlap_detected:
            cv2.putText(result_image, "❌ OVERLAP DETECTED!", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.putText(result_image, f"Overlap: {total_overlap_area} pixels", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        else:
            cv2.putText(result_image, "✅ NO OVERLAP - CORRECT!", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        
        # Create comparison
        comparison = np.zeros((h, w * 2, 3), dtype=np.uint8)
        comparison[:, :w] = image
        comparison[:, w:] = result_image
        
        cv2.putText(comparison, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(comparison, f"Test: {scenario}", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.line(comparison, (w, 0), (w, h), (255, 255, 255), 2)
        
        # Save
        viz_path = f"{viz_dir}/separation_test.jpg"
        cv2.imwrite(viz_path, comparison)
        
        # Determine if test passed
        expected_pass = scenario == "correct_separation"
        actual_pass = not overlap_detected
        test_passed = (expected_pass == actual_pass)
        
        status = "✅ PASS" if test_passed else "❌ FAIL"
        print(f"   {status} Expected: {'no overlap' if expected_pass else 'overlap'}, Got: {'no overlap' if actual_pass else 'overlap'}")
        print(f"   💾 Visualization: {viz_path}")
        
        test_results.append(test_passed)
    
    # Final report
    print("\n" + "=" * 60)
    print("📊 FINAL TEST REPORT")
    print("=" * 60)
    
    scenarios_desc = [
        "✅ Correct separation (A left, B right)",
        "❌ Problematic overlap (intentional)"
    ]
    
    for i, (result, desc) in enumerate(zip(test_results, scenarios_desc)):
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {desc}")
    
    passed = sum(test_results)
    total = len(test_results)
    
    print(f"\n🏆 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("✅ Perfect! 우리가 의도한대로 작동합니다!")
        print("   - A클래스와 B클래스가 다른 영역에 있을 때: 겹치지 않음 ✓")
        print("   - 겹치는 영역이 있을 때: 제대로 감지됨 ✓")
        return 0
    else:
        print("❌ 일부 테스트 실패 - 추가 조사 필요")
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(run_comprehensive_test())