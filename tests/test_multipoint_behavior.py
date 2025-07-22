#!/usr/bin/env python3
"""
Test script to analyze SAM2 multi-point behavior
Checks if multiple points return a single combined polygon or separate polygons
"""

import requests
import json
import time

def test_multipoint_sam2(api_url: str, points_list: list, test_name: str):
    """Test SAM2 with multiple points"""
    
    test_image_url = "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
    
    payload = {
        "imageId": f"multipoint-test-{test_name}",
        "imageUrl": test_image_url,
        "classes": ["tree"],
        "shapes": [],
        "marks": [],
        "points": points_list,
        "imageWidth": 640,
        "imageHeight": 480
    }
    
    print(f"\n🧪 Testing {test_name}")
    print(f"📍 Input points: {points_list} (count: {len(points_list)})")
    
    try:
        start_time = time.time()
        response = requests.post(f"{api_url}/api/v3/sam/inference/", json=payload)
        request_time = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            shapes_count = len(result.get("shapes", []))
            total_detections = result.get("total_detections", 0)
            
            print(f"✅ Success! Response time: {request_time:.2f}s")
            print(f"📊 Results:")
            print(f"   - Shapes returned: {shapes_count}")
            print(f"   - Total detections: {total_detections}")
            
            # Analyze behavior
            if len(points_list) > 1:
                if shapes_count == 1:
                    print(f"🎯 CORRECT: Multi-point ({len(points_list)} points) → Single combined polygon")
                    analysis = "COMBINED_POLYGON"
                else:
                    print(f"⚠️  ISSUE: Multi-point ({len(points_list)} points) → {shapes_count} separate polygons")
                    analysis = "SEPARATE_POLYGONS"
            else:
                analysis = "SINGLE_POINT"
                print(f"📌 Single point baseline")
            
            # Show shape details
            if shapes_count > 0:
                for i, shape in enumerate(result.get("shapes", [])):
                    point_count = len(shape.get("points", []))
                    print(f"   - Shape {i+1}: {point_count} polygon points, class='{shape.get('className', 'unknown')}'")
            
            return {
                "success": True,
                "input_points": len(points_list),
                "output_shapes": shapes_count,
                "total_detections": total_detections,
                "analysis": analysis,
                "response_time": request_time
            }
        else:
            print(f"❌ Request failed: {response.status_code}")
            print(f"📝 Error: {response.text}")
            return {"success": False, "error": response.status_code}
            
    except Exception as e:
        print(f"❌ Exception: {str(e)}")
        return {"success": False, "error": str(e)}

def main():
    api_url = "http://172.16.62.23:8000"
    
    print("🔬 SAM2 Multi-Point Behavior Analysis")
    print("=" * 60)
    print("🎯 Expected: Multi-point inputs should return SINGLE combined polygon")
    print("❌ Issue: If returning multiple separate polygons for each point")
    
    test_cases = [
        {
            "name": "single-point-baseline",
            "points": [[200, 200]]
        },
        {
            "name": "two-points-nearby", 
            "points": [[200, 200], [220, 220]]
        },
        {
            "name": "three-points-triangle",
            "points": [[200, 200], [300, 200], [250, 300]]
        },
        {
            "name": "four-points-scattered",
            "points": [[150, 150], [350, 150], [150, 350], [350, 350]]
        },
        {
            "name": "five-points-complex",
            "points": [[200, 200], [250, 180], [300, 220], [280, 280], [220, 300]]
        }
    ]
    
    results = []
    for test_case in test_cases:
        result = test_multipoint_sam2(api_url, test_case["points"], test_case["name"])
        results.append(result)
    
    print("\n" + "=" * 60)
    print("📋 ANALYSIS SUMMARY")
    print("=" * 60)
    
    combined_count = 0
    separate_count = 0
    
    for i, result in enumerate(results):
        test_case = test_cases[i]
        if result.get("success"):
            analysis = result.get("analysis", "UNKNOWN")
            input_points = result.get("input_points", 0)
            output_shapes = result.get("output_shapes", 0)
            
            print(f"📊 {test_case['name']}:")
            print(f"   Input: {input_points} points → Output: {output_shapes} shapes")
            
            if analysis == "COMBINED_POLYGON":
                print(f"   ✅ CORRECT: Combined polygon behavior")
                combined_count += 1
            elif analysis == "SEPARATE_POLYGONS":
                print(f"   ❌ ISSUE: Separate polygons (should be combined)")
                separate_count += 1
            elif analysis == "SINGLE_POINT":
                print(f"   📌 Single point baseline")
        else:
            print(f"❌ {test_case['name']}: FAILED")
    
    print(f"\n🎯 BEHAVIOR ANALYSIS:")
    if separate_count > 0:
        print(f"❌ ISSUE FOUND: {separate_count} multi-point tests returned separate polygons")
        print(f"🔧 NEEDS FIX: Multi-point inputs should return single combined polygon")
        print(f"💡 SAM2 should fuse multiple points into one segmentation mask")
    elif combined_count > 0:
        print(f"✅ CORRECT: {combined_count} multi-point tests returned combined polygons")
        print(f"🎯 SAM2 properly fuses multiple points into single segmentation")
    else:
        print(f"⚠️  INCONCLUSIVE: No multi-point tests succeeded")
    
    return 0 if separate_count == 0 else 1

if __name__ == "__main__":
    exit(main())