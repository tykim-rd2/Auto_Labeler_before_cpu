#!/usr/bin/env python3
"""
Test script to debug single point SAM2 request returning 2 overlapping polygons
"""

import requests
import json
import time

def test_single_point_overlap():
    """Test single point request and analyze overlap issue"""
    
    api_url = "http://172.16.62.23:8000"
    test_image_url = "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
    
    print("🧪 Testing Single Point SAM2 Overlap Issue")
    print("=" * 60)
    
    # Test single point at different locations
    test_cases = [
        {"name": "center", "point": [320, 240]},
        {"name": "upper-left", "point": [150, 150]}, 
        {"name": "tree-area", "point": [200, 200]},
        {"name": "different-area", "point": [400, 300]}
    ]
    
    for test_case in test_cases:
        payload = {
            "imageId": f"single-point-{test_case['name']}",
            "imageUrl": test_image_url,
            "classes": ["tree"],
            "shapes": [],
            "marks": [],
            "points": [test_case["point"]],
            "imageWidth": 640,
            "imageHeight": 480
        }
        
        print(f"\n🔍 Testing {test_case['name']} at {test_case['point']}")
        
        try:
            start_time = time.time()
            response = requests.post(f"{api_url}/api/v3/sam/inference/", json=payload)
            request_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                shapes = result.get("shapes", [])
                total_detections = result.get("total_detections", 0)
                
                print(f"✅ Response time: {request_time:.2f}s")
                print(f"📊 Results:")
                print(f"   - Shapes: {len(shapes)}")
                print(f"   - Total detections: {total_detections}")
                
                # Analyze each shape
                if len(shapes) > 1:
                    print(f"❌ ISSUE CONFIRMED: Single point returned {len(shapes)} shapes")
                    
                    # Check for overlap
                    for i, shape in enumerate(shapes):
                        points = shape.get("points", [])
                        shape_id = shape.get("id", "unknown")
                        class_name = shape.get("className", "unknown")
                        
                        # Calculate bounding box
                        if points:
                            x_coords = [p.get('x', 0) for p in points]
                            y_coords = [p.get('y', 0) for p in points]
                            min_x, max_x = min(x_coords), max(x_coords)
                            min_y, max_y = min(y_coords), max(y_coords)
                            area = (max_x - min_x) * (max_y - min_y)
                            
                            print(f"   🔸 Shape {i+1}: {len(points)} points")
                            print(f"      - ID: {shape_id}")
                            print(f"      - Class: {class_name}")
                            print(f"      - BBox: ({min_x:.0f}, {min_y:.0f}) to ({max_x:.0f}, {max_y:.0f})")
                            print(f"      - Size: {max_x-min_x:.0f} x {max_y-min_y:.0f} (area: {area:.0f})")
                    
                    # Check for overlap between shapes
                    if len(shapes) >= 2:
                        shape1_points = shapes[0].get("points", [])
                        shape2_points = shapes[1].get("points", [])
                        
                        if shape1_points and shape2_points:
                            # Get bounding boxes
                            bbox1 = get_bbox(shape1_points)
                            bbox2 = get_bbox(shape2_points)
                            
                            overlap = check_bbox_overlap(bbox1, bbox2)
                            print(f"   🔄 Overlap detection: {overlap}")
                    
                elif len(shapes) == 1:
                    print(f"✅ CORRECT: Single point returned 1 shape")
                    shape = shapes[0]
                    points = shape.get("points", [])
                    print(f"   - Points: {len(points)}")
                    print(f"   - ID: {shape.get('id', 'unknown')}")
                    print(f"   - Class: {shape.get('className', 'unknown')}")
                else:
                    print(f"⚠️  No shapes returned")
                    
            else:
                print(f"❌ Request failed: {response.status_code}")
                print(f"📝 Error: {response.text}")
                
        except Exception as e:
            print(f"❌ Exception: {str(e)}")
    
    print(f"\n" + "=" * 60)
    print("🎯 ANALYSIS SUMMARY")
    print("=" * 60)
    print("Issue: Single point requests returning multiple overlapping polygons")
    print("Expected: 1 polygon per single point request")
    print("Next: Identify root cause and implement fix")

def get_bbox(points):
    """Calculate bounding box from points"""
    if not points:
        return None
    x_coords = [p.get('x', 0) for p in points]
    y_coords = [p.get('y', 0) for p in points]
    return {
        'min_x': min(x_coords),
        'max_x': max(x_coords),
        'min_y': min(y_coords),
        'max_y': max(y_coords)
    }

def check_bbox_overlap(bbox1, bbox2):
    """Check if two bounding boxes overlap"""
    if not bbox1 or not bbox2:
        return "Unknown"
    
    # Check for no overlap
    if (bbox1['max_x'] < bbox2['min_x'] or bbox2['max_x'] < bbox1['min_x'] or
        bbox1['max_y'] < bbox2['min_y'] or bbox2['max_y'] < bbox1['min_y']):
        return "No overlap"
    
    # Calculate overlap area
    overlap_width = min(bbox1['max_x'], bbox2['max_x']) - max(bbox1['min_x'], bbox2['min_x'])
    overlap_height = min(bbox1['max_y'], bbox2['max_y']) - max(bbox1['min_y'], bbox2['min_y'])
    overlap_area = overlap_width * overlap_height
    
    bbox1_area = (bbox1['max_x'] - bbox1['min_x']) * (bbox1['max_y'] - bbox1['min_y'])
    bbox2_area = (bbox2['max_x'] - bbox2['min_x']) * (bbox2['max_y'] - bbox2['min_y'])
    
    overlap_pct = (overlap_area / min(bbox1_area, bbox2_area)) * 100
    
    return f"Overlaps {overlap_pct:.1f}%"

if __name__ == "__main__":
    test_single_point_overlap()