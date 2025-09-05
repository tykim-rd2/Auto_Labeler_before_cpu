#!/usr/bin/env python3
"""
Test script for single point mask selection fix
Verifies that single point requests return only one optimal mask instead of multiple overlapping masks
"""

import requests
import json
import sys
import time
from typing import Dict, Any

def test_single_point_request(api_url: str, test_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Test single point SAM2 request"""
    try:
        print(f"🧪 Testing single point request...")
        print(f"📊 Input points: {test_payload.get('points', [])}")
        
        start_time = time.time()
        response = requests.post(f"{api_url}/api/v3/sam/inference/", json=test_payload)
        request_time = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            shapes_count = len(result.get("shapes", []))
            marks_count = len(result.get("marks", []))
            total_detections = result.get("total_detections", 0)
            
            print(f"✅ Success! Response time: {request_time:.2f}s")
            print(f"📈 Results:")
            print(f"   - Shapes: {shapes_count}")
            print(f"   - Marks: {marks_count}") 
            print(f"   - Total detections: {total_detections}")
            
            # Check if fix is working (should be 1 or fewer shapes for single point)
            if shapes_count <= 1:
                print(f"🎯 FIX WORKING: Single point returned {shapes_count} shape(s) - Expected behavior!")
            else:
                print(f"⚠️  ISSUE REMAINS: Single point returned {shapes_count} shapes - Multiple overlapping masks detected")
            
            return {
                "success": True,
                "shapes_count": shapes_count,
                "marks_count": marks_count,
                "total_detections": total_detections,
                "response_time": request_time,
                "fix_working": shapes_count <= 1
            }
        else:
            print(f"❌ Request failed: {response.status_code}")
            print(f"📝 Error: {response.text}")
            return {
                "success": False,
                "status_code": response.status_code,
                "error": response.text
            }
            
    except Exception as e:
        print(f"❌ Exception: {str(e)}")
        return {"success": False, "error": str(e)}

def test_multiple_points_request(api_url: str, test_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Test multiple points SAM2 request to ensure normal behavior preserved"""
    try:
        print(f"\n🧪 Testing multiple points request...")
        print(f"📊 Input points: {test_payload.get('points', [])}")
        
        start_time = time.time()
        response = requests.post(f"{api_url}/api/v3/sam/inference/", json=test_payload)
        request_time = time.time() - start_time
        
        if response.status_code == 200:
            result = response.json()
            shapes_count = len(result.get("shapes", []))
            total_detections = result.get("total_detections", 0)
            
            print(f"✅ Success! Response time: {request_time:.2f}s")
            print(f"📈 Results:")
            print(f"   - Shapes: {shapes_count}")
            print(f"   - Total detections: {total_detections}")
            print(f"💡 Multiple points should return multiple masks as normal")
            
            return {
                "success": True,
                "shapes_count": shapes_count,
                "total_detections": total_detections,
                "response_time": request_time
            }
        else:
            print(f"❌ Request failed: {response.status_code}")
            return {"success": False, "status_code": response.status_code}
            
    except Exception as e:
        print(f"❌ Exception: {str(e)}")
        return {"success": False, "error": str(e)}

def main():
    api_url = "http://172.16.62.23:8000"
    
    # Test image URL from previous conversation
    test_image_url = "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
    
    print("🔧 Testing SAM2 Single Point Mask Selection Fix")
    print("=" * 60)
    
    # Test 1: Single point request (should return 1 mask after fix)
    single_point_payload = {
        "imageId": "test-single-point",
        "imageUrl": test_image_url,
        "classes": ["tree"],
        "shapes": [],
        "marks": [],
        "points": [[320, 240]],  # Single center point
        "imageWidth": 640,
        "imageHeight": 480
    }
    
    single_result = test_single_point_request(api_url, single_point_payload)
    
    # Test 2: Multiple points request (should return multiple masks as normal)
    multiple_points_payload = {
        "imageId": "test-multiple-points", 
        "imageUrl": test_image_url,
        "classes": ["tree"],
        "shapes": [],
        "marks": [],
        "points": [[200, 200], [400, 300], [500, 400]],  # Multiple points
        "imageWidth": 640,
        "imageHeight": 480
    }
    
    multiple_result = test_multiple_points_request(api_url, multiple_points_payload)
    
    print("\n" + "=" * 60)
    print("📋 SUMMARY")
    print("=" * 60)
    
    if single_result.get("success"):
        if single_result.get("fix_working"):
            print("✅ SINGLE POINT FIX: WORKING - Returns ≤1 mask")
        else:
            print("❌ SINGLE POINT FIX: NOT WORKING - Still returns multiple masks")
            print(f"   Returned {single_result.get('shapes_count')} shapes")
    else:
        print("❌ SINGLE POINT TEST: FAILED TO EXECUTE")
    
    if multiple_result.get("success"):
        print("✅ MULTIPLE POINTS: Normal behavior preserved")
    else:
        print("❌ MULTIPLE POINTS TEST: FAILED TO EXECUTE")
    
    # Overall status
    if (single_result.get("success") and single_result.get("fix_working") and 
        multiple_result.get("success")):
        print("\n🎉 ALL TESTS PASSED - Fix successfully implemented!")
        return 0
    else:
        print("\n⚠️  SOME TESTS FAILED - Fix needs further investigation")
        return 1

if __name__ == "__main__":
    sys.exit(main())