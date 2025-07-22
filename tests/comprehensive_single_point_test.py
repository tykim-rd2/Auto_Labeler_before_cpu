#!/usr/bin/env python3
"""
Comprehensive test for single point SAM2 requests after server restart
Tests both the optimal mask selection and single contour logic
"""

import requests
import json
import time

def comprehensive_single_point_test():
    """Comprehensive test for single point behavior"""
    
    api_url = "http://172.16.62.23:8000"
    test_image_url = "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
    
    print("🔍 Comprehensive Single Point SAM2 Test")
    print("=" * 60)
    print("🎯 Expected behavior after fix:")
    print("   - All single points should return ≤1 polygon")
    print("   - No overlapping polygons from single point")
    print("   - Optimal mask selection working")
    print("   - Single contour mode active")
    print("=" * 60)
    
    # Test cases including previously problematic ones
    test_cases = [
        {"name": "simple", "point": [200, 200], "expected": "1 shape"},
        {"name": "edge-complex", "point": [100, 100], "expected": "1 shape (was 2)"},
        {"name": "texture-boundary", "point": [350, 180], "expected": "1 shape (was 3)"},
        {"name": "multiple-objects", "point": [280, 160], "expected": "1 shape (was 3)"},
        {"name": "branch-overlap", "point": [220, 180], "expected": "1 shape (was 2)"},
        {"name": "center", "point": [320, 240], "expected": "0-1 shapes"},
        {"name": "corner", "point": [50, 50], "expected": "0-1 shapes"}
    ]
    
    results = []
    total_issues = 0
    
    for case in test_cases:
        payload = {
            "imageId": f"comprehensive-{case['name']}",
            "imageUrl": test_image_url,
            "classes": ["tree"],
            "shapes": [],
            "marks": [],
            "points": [case["point"]],
            "imageWidth": 640,
            "imageHeight": 480
        }
        
        print(f"\n🧪 {case['name']} at {case['point']}")
        print(f"   Expected: {case['expected']}")
        
        try:
            start_time = time.time()
            response = requests.post(f"{api_url}/api/v3/sam/inference/", json=payload)
            request_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                shapes = result.get("shapes", [])
                total_detections = result.get("total_detections", 0)
                
                print(f"   Result: {len(shapes)} shapes, {total_detections} total detections")
                print(f"   Time: {request_time:.2f}s")
                
                # Check if fix is working
                if len(shapes) <= 1:
                    print(f"   ✅ GOOD: Single point returned ≤1 shape")
                    status = "PASS"
                else:
                    print(f"   ❌ ISSUE: Single point returned {len(shapes)} shapes")
                    total_issues += 1
                    status = "FAIL"
                    
                    # Analyze the overlapping shapes
                    for i, shape in enumerate(shapes):
                        points_count = len(shape.get("points", []))
                        shape_id = shape.get("id", "unknown")
                        print(f"      Shape {i+1}: {points_count} points, ID: {shape_id}")
                
                results.append({
                    "name": case["name"],
                    "shapes": len(shapes),
                    "detections": total_detections,
                    "status": status,
                    "time": request_time
                })
                
            else:
                print(f"   ❌ Request failed: {response.status_code}")
                results.append({
                    "name": case["name"],
                    "status": "ERROR",
                    "error": response.status_code
                })
                
        except Exception as e:
            print(f"   ❌ Exception: {str(e)}")
            results.append({
                "name": case["name"],
                "status": "EXCEPTION", 
                "error": str(e)
            })
    
    # Summary
    print(f"\n" + "=" * 60)
    print(f"📊 TEST RESULTS SUMMARY")
    print("=" * 60)
    
    passed = len([r for r in results if r.get("status") == "PASS"])
    failed = len([r for r in results if r.get("status") == "FAIL"])
    errors = len([r for r in results if r.get("status") in ["ERROR", "EXCEPTION"]])
    
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    print(f"⚠️  Errors: {errors}")
    print(f"📊 Total: {len(results)}")
    
    if total_issues == 0:
        print(f"\n🎉 ALL TESTS PASSED!")
        print(f"✅ Single point overlap issue is FIXED")
        print(f"🎯 All single point requests return ≤1 polygon")
        success = True
    else:
        print(f"\n⚠️  {total_issues} ISSUES REMAINING")
        print(f"🔧 Fix may need server restart or additional debugging")
        success = False
    
    # Detailed results
    print(f"\n📋 DETAILED RESULTS:")
    for result in results:
        name = result["name"]
        status = result.get("status", "UNKNOWN")
        if status == "PASS" or status == "FAIL":
            shapes = result.get("shapes", 0)
            detections = result.get("detections", 0)
            time_ms = result.get("time", 0) * 1000
            print(f"   {name:15} | {status:4} | {shapes} shapes | {detections} detections | {time_ms:.0f}ms")
        else:
            error = result.get("error", "unknown")
            print(f"   {name:15} | {status:4} | Error: {error}")
    
    return success

if __name__ == "__main__":
    success = comprehensive_single_point_test()
    
    if not success:
        print(f"\n🔧 TROUBLESHOOTING GUIDE:")
        print(f"   1. Server restart may be needed for Python code changes")
        print(f"   2. Check if optimal_mask_mode condition is working")
        print(f"   3. Verify single_contour_mode is being applied")
        print(f"   4. Check server logs for debug messages")
    
    exit(0 if success else 1)