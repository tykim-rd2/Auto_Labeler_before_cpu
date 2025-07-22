#!/usr/bin/env python3
"""
Create test data for multi-class overlap testing
Simulates API responses for different class labelings
"""

import json
import os

def create_test_response(image_url, class_name, points_data, shape_id_suffix):
    """Create a simulated API response with polygon data"""
    
    # Convert points to API format
    polygon_points = []
    for point in points_data:
        polygon_points.append({"x": float(point[0]), "y": float(point[1]), "isHighlighted": False, "isSelected": False})
    
    # Create shape data
    shape = {
        "id": f"test_seg_{shape_id_suffix}",
        "type": "polygon", 
        "classId": class_name,
        "className": class_name,
        "points": polygon_points,
        "isClosed": True,
        "metadata": {
            "confidence": 0.85,
            "predicted_iou": 0.85,
            "is_separated": True,
            "segment_index": int(shape_id_suffix),
            "mask_area": len(points_data) * 100,
            "circularity": 0.7
        }
    }
    
    # Create full response
    response = {
        "imageId": f"test-{class_name}",
        "imageUrl": image_url,
        "shapes": [shape],
        "marks": [],
        "imageWidth": 640,
        "imageHeight": 480,
        "processing_times": {
            "total_duration_ms": 45.5,
            "inference_ms": 45.5,
            "post_processing_ms": 0.0
        },
        "total_detections": 1
    }
    
    return response

def main():
    # Configuration
    output_dir = "./multi_class_test_results"
    os.makedirs(f"{output_dir}/class_a", exist_ok=True)
    os.makedirs(f"{output_dir}/class_b", exist_ok=True)
    
    # Test image URL
    image_url = "http://172.16.62.23:8082/proxy.jpg"
    
    # Define test scenarios
    scenarios = [
        {
            "name": "non_overlapping",
            "description": "Classes in separate areas (should pass)",
            "class_a": {
                "name": "tree",
                "points": [[100, 150], [200, 150], [200, 300], [100, 300]]  # Left rectangle
            },
            "class_b": {
                "name": "object", 
                "points": [[400, 150], [500, 150], [500, 300], [400, 300]]  # Right rectangle
            }
        },
        {
            "name": "overlapping",
            "description": "Classes with overlap (should fail)",
            "class_a": {
                "name": "tree",
                "points": [[150, 150], [350, 150], [350, 300], [150, 300]]  # Left-center rectangle
            },
            "class_b": {
                "name": "object",
                "points": [[300, 150], [500, 150], [500, 300], [300, 300]]  # Right-center rectangle (overlaps)
            }
        }
    ]
    
    for scenario in scenarios:
        print(f"\n📋 Creating test data for: {scenario['name']}")
        print(f"   {scenario['description']}")
        
        scenario_dir = f"{output_dir}/{scenario['name']}"
        os.makedirs(f"{scenario_dir}/class_a", exist_ok=True)
        os.makedirs(f"{scenario_dir}/class_b", exist_ok=True)
        
        # Create Class A response
        class_a_response = create_test_response(
            image_url,
            scenario["class_a"]["name"],
            scenario["class_a"]["points"],
            "001"
        )
        
        class_a_file = f"{scenario_dir}/class_a/{scenario['class_a']['name']}_result.json"
        with open(class_a_file, 'w') as f:
            json.dump(class_a_response, f, indent=2)
        print(f"   ✅ Class A data: {class_a_file}")
        
        # Create Class B response  
        class_b_response = create_test_response(
            image_url,
            scenario["class_b"]["name"], 
            scenario["class_b"]["points"],
            "002"
        )
        
        class_b_file = f"{scenario_dir}/class_b/{scenario['class_b']['name']}_result.json"
        with open(class_b_file, 'w') as f:
            json.dump(class_b_response, f, indent=2)
        print(f"   ✅ Class B data: {class_b_file}")

if __name__ == "__main__":
    main()