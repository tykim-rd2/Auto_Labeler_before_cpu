#!/usr/bin/env python3
"""
Simple debug test for SAM2 multi-point behavior
"""

import requests
import json

def simple_test():
    api_url = "http://172.16.62.23:8000"
    test_image_url = "http://172.16.62.65:3000/api/proxy?url=https%3A%2F%2Fmtruk-main-bucket.s3.us-east-2.amazonaws.com%2Fdatasets%2Forchard_test_250530%2Fframe00832.jpg%3FX-Amz-Algorithm%3DAWS4-HMAC-SHA256%26X-Amz-Content-Sha256%3DUNSIGNED-PAYLOAD%26X-Amz-Credential%3DAKIA6JQ445PYBN7OLFWO%252F20250722%252Fus-east-2%252Fs3%252Faws4_request%26X-Amz-Date%3D20250722T054301Z%26X-Amz-Expires%3D87000%26X-Amz-Signature%3Df6288fb7be77f6d91582d0b6f63143951aba72acb812751c96952c268a6916e9%26X-Amz-SignedHeaders%3Dhost%26x-amz-checksum-mode%3DENABLED%26x-id%3DGetObject"
    
    print("🔬 Simple Debug Test")
    
    test_cases = [
        {"name": "1 point", "points": [[200, 200]]},
        {"name": "2 points", "points": [[200, 200], [300, 200]]},
        {"name": "3 points", "points": [[200, 200], [300, 200], [250, 300]]}
    ]
    
    for test in test_cases:
        payload = {
            "imageId": f"debug-{test['name'].replace(' ', '-')}",
            "imageUrl": test_image_url,
            "classes": ["tree"],
            "shapes": [],
            "marks": [],
            "points": test["points"],
            "imageWidth": 640,
            "imageHeight": 480
        }
        
        response = requests.post(f"{api_url}/api/v3/sam/inference/", json=payload)
        
        if response.status_code == 200:
            result = response.json()
            shapes_count = len(result.get("shapes", []))
            print(f"📊 {test['name']}: {shapes_count} shapes")
        else:
            print(f"❌ {test['name']}: Error {response.status_code}")

if __name__ == "__main__":
    simple_test()