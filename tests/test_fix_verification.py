#!/usr/bin/env python3
"""
Test to verify the single point overlap fix
"""

import requests
import json

def test_fix_verification():
    """Test the fixed single point behavior"""
    
    api_url = "http://172.16.62.23:8000"
    test_image_url = "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
    
    print("🔧 Testing Single Point Overlap Fix")
    print("=" * 50)
    
    # Test the problematic cases from previous analysis
    problematic_cases = [
        {"name": "edge-complex-area", "point": [100, 100], "before": 2},
        {"name": "texture-boundary", "point": [350, 180], "before": 3},
        {"name": "multiple-objects", "point": [280, 160], "before": 3},
        {"name": "branch-overlap", "point": [220, 180], "before": 2}
    ]
    
    fixed_count = 0
    
    for case in problematic_cases:
        payload = {
            "imageId": f"fix-test-{case['name']}",
            "imageUrl": test_image_url,
            "classes": ["tree"],
            "shapes": [],
            "marks": [],
            "points": [case["point"]],
            "imageWidth": 640,
            "imageHeight": 480
        }
        
        print(f"\n🧪 Testing {case['name']} at {case['point']}")
        print(f"   Previously: {case['before']} shapes")
        
        try:
            response = requests.post(f"{api_url}/api/v3/sam/inference/", json=payload)
            
            if response.status_code == 200:
                result = response.json()
                shapes = result.get("shapes", [])
                
                print(f"   Now: {len(shapes)} shapes")
                
                if len(shapes) <= 1:
                    print(f"   ✅ FIXED: {case['before']} → {len(shapes)} shapes")
                    fixed_count += 1
                    
                    if len(shapes) == 1:
                        shape = shapes[0]
                        points = shape.get("points", [])
                        shape_id = shape.get("id", "unknown")
                        print(f"      Shape: {len(points)} points, ID: {shape_id}")
                else:
                    print(f"   ❌ NOT FIXED: Still {len(shapes)} shapes")
                    
            else:
                print(f"   ❌ Request failed: {response.status_code}")
                
        except Exception as e:
            print(f"   ❌ Exception: {str(e)}")
    
    print(f"\n" + "=" * 50)
    print(f"🎯 FIX VERIFICATION RESULTS")
    print("=" * 50)
    
    if fixed_count == len(problematic_cases):
        print(f"✅ ALL CASES FIXED: {fixed_count}/{len(problematic_cases)}")
        print(f"🎉 Single point requests now return single polygons!")
        print(f"💡 Fix successfully prevents overlapping polygons")
        return True
    else:
        print(f"⚠️  PARTIAL FIX: {fixed_count}/{len(problematic_cases)} cases fixed")
        print(f"🔧 Some cases may need additional investigation")
        return False

if __name__ == "__main__":
    success = test_fix_verification()
    exit(0 if success else 1)