#!/usr/bin/env python3
"""
Debug script to analyze SAM2 mask contours for multi-point inputs
"""

import requests
import json
import cv2
import numpy as np

def test_single_mask_contours():
    """Test what happens with SAM2 mask contours"""
    
    api_url = "http://172.16.62.23:8000"
    test_image_url = "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
    
    # Test case: 3 points that might create disconnected regions
    payload = {
        "imageId": "debug-contours",
        "imageUrl": test_image_url,
        "classes": ["tree"],
        "shapes": [],
        "marks": [],
        "points": [[200, 200], [300, 200], [250, 300]],  # Triangle formation
        "imageWidth": 640,
        "imageHeight": 480
    }
    
    print("🔬 Debugging SAM2 Mask Contours")
    print("=" * 50)
    print(f"📍 Test points: {payload['points']}")
    
    response = requests.post(f"{api_url}/api/v3/sam/inference/", json=payload)
    
    if response.status_code == 200:
        result = response.json()
        shapes = result.get("shapes", [])
        
        print(f"📊 SAM2 returned {len(shapes)} shapes")
        
        for i, shape in enumerate(shapes):
            points = shape.get("points", [])
            print(f"\n🔍 Shape {i+1}:")
            print(f"   - Points: {len(points)}")
            print(f"   - Class: {shape.get('className')}")
            print(f"   - ID: {shape.get('id')}")
            
            # Calculate bounding box
            if points:
                x_coords = [p['x'] for p in points]
                y_coords = [p['y'] for p in points]
                min_x, max_x = min(x_coords), max(x_coords)
                min_y, max_y = min(y_coords), max(y_coords)
                
                print(f"   - Bbox: ({min_x:.0f}, {min_y:.0f}) to ({max_x:.0f}, {max_y:.0f})")
                print(f"   - Size: {max_x-min_x:.0f} x {max_y-min_y:.0f}")
        
        print(f"\n🤔 Analysis:")
        print(f"   - Input: 3 points (should be 1 combined polygon)")
        print(f"   - Output: {len(shapes)} shapes")
        
        if len(shapes) == 1:
            print(f"   ✅ CORRECT: Single combined polygon")
        else:
            print(f"   ❌ ISSUE: Multiple separate polygons")
            print(f"   💡 SAM2 mask likely has disconnected contours")
            print(f"   🔧 Need to decide: combine contours or use largest?")
    
    else:
        print(f"❌ Request failed: {response.status_code}")

if __name__ == "__main__":
    test_single_mask_contours()