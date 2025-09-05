#!/usr/bin/env python3
"""
Test for SAM2 single point requests that might produce disconnected contours
"""

import requests
import json
import time

def test_potential_multi_contour_scenarios():
    """Test scenarios that might produce multiple contours in a single mask"""
    
    api_url = "http://172.16.62.23:8000"
    test_image_url = "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
    
    print("🔍 Testing Scenarios that Might Cause Multiple Contours")
    print("=" * 65)
    
    # Test edge cases that might cause disconnected regions
    test_scenarios = [
        {"name": "edge-complex-area", "point": [100, 100], "desc": "Complex boundary area"},
        {"name": "tree-junction", "point": [300, 250], "desc": "Multiple tree junction"},
        {"name": "shadow-edge", "point": [180, 350], "desc": "Shadow boundary area"},
        {"name": "partial-occlusion", "point": [450, 200], "desc": "Partially occluded object"},
        {"name": "texture-boundary", "point": [350, 180], "desc": "Texture transition zone"},
        {"name": "low-contrast", "point": [120, 300], "desc": "Low contrast region"},
        {"name": "multiple-objects", "point": [280, 160], "desc": "Between multiple objects"},
        {"name": "branch-overlap", "point": [220, 180], "desc": "Overlapping branches"}
    ]
    
    problematic_cases = []
    
    for scenario in test_scenarios:
        payload = {
            "imageId": f"contour-test-{scenario['name']}",
            "imageUrl": test_image_url,
            "classes": ["tree"],
            "shapes": [],
            "marks": [],
            "points": [scenario["point"]],
            "imageWidth": 640,
            "imageHeight": 480
        }
        
        print(f"\n🧪 {scenario['name']}: {scenario['desc']}")
        print(f"   Point: {scenario['point']}")
        
        try:
            response = requests.post(f"{api_url}/api/v3/sam/inference/", json=payload)
            
            if response.status_code == 200:
                result = response.json()
                shapes = result.get("shapes", [])
                
                print(f"   Results: {len(shapes)} shapes")
                
                if len(shapes) > 1:
                    print(f"   ❌ FOUND ISSUE: Single point returned {len(shapes)} shapes!")
                    problematic_cases.append(scenario)
                    
                    # Analyze the shapes
                    for i, shape in enumerate(shapes):
                        points = shape.get("points", [])
                        shape_id = shape.get("id", "unknown")
                        
                        if points:
                            x_coords = [p.get('x', 0) for p in points]
                            y_coords = [p.get('y', 0) for p in points]
                            min_x, max_x = min(x_coords), max(x_coords)
                            min_y, max_y = min(y_coords), max(y_coords)
                            area = (max_x - min_x) * (max_y - min_y)
                            
                            print(f"      Shape {i+1}: {len(points)} pts, ID: {shape_id}")
                            print(f"         BBox: ({min_x:.0f},{min_y:.0f})-({max_x:.0f},{max_y:.0f})")
                            print(f"         Area: {area:.0f}")
                    
                elif len(shapes) == 1:
                    print(f"   ✅ OK: Single shape as expected")
                else:
                    print(f"   ⚠️  No detection")
                    
            else:
                print(f"   ❌ Request failed: {response.status_code}")
                
        except Exception as e:
            print(f"   ❌ Exception: {str(e)}")
        
        time.sleep(0.1)  # Small delay between requests
    
    print(f"\n" + "=" * 65)
    print("🎯 ANALYSIS RESULTS")
    print("=" * 65)
    
    if problematic_cases:
        print(f"❌ FOUND {len(problematic_cases)} PROBLEMATIC CASES:")
        for case in problematic_cases:
            print(f"   - {case['name']}: {case['desc']} at {case['point']}")
        
        print(f"\n🔧 ROOT CAUSE ANALYSIS:")
        print(f"   Single SAM2 masks contain multiple disconnected contours")
        print(f"   Each contour is processed as separate polygon")
        print(f"   Need to ensure single point mode uses only largest contour")
        
        return problematic_cases
    else:
        print(f"✅ No problematic cases found in current tests")
        print(f"   All single point requests returned 0-1 shapes correctly")
        print(f"   The reported issue might be from different conditions")
        return []

if __name__ == "__main__":
    problematic = test_potential_multi_contour_scenarios()
    
    if problematic:
        print(f"\n⚡ NEXT STEPS:")
        print(f"   1. Analyze why these specific points cause multiple contours")
        print(f"   2. Ensure single-point mode uses largest-contour-only logic")
        print(f"   3. Test fix with these specific scenarios")
    else:
        print(f"\n🤔 INVESTIGATION NEEDED:")
        print(f"   User reported 2 overlapping polygons from single point")
        print(f"   Current tests don't reproduce the issue")
        print(f"   May need different image or specific conditions")