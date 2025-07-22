#!/bin/bash

# Multi-Class Labeling Test Script
# Tests A class labeling followed by B class labeling in different areas
# Verifies no unwanted overlap occurs

# --- Configuration ---
IMAGE_DIR="/home/ailab/workspace/tykim/project/Auto_Labeler/tests"
API_BASE_URL="${API_BASE_URL:-http://172.16.62.23:8000}"
OUTPUT_DIR="./multi_class_test_results"
TEMP_PORT="8082"

# Test image and areas
TEST_IMAGE="proxy.jpg"
CLASS_A="tree"
CLASS_B="object"

# Define different areas for testing (non-overlapping regions)
# Area A: Left side of image (tree areas)
POINTS_A='[[100, 150], [200, 200], [150, 300]]'
# Area B: Right side of image (different objects)  
POINTS_B='[[400, 150], [500, 200], [450, 300]]'

# --- Functions ---

print_header() {
    echo "=================================="
    echo "$1"
    echo "=================================="
}

print_status() {
    echo "🔄 $1"
}

print_success() {
    echo "✅ $1"
}

print_error() {
    echo "❌ $1"
}

print_info() {
    echo "ℹ️  $1"
}

setup_test_environment() {
    print_status "Setting up multi-class test environment"
    mkdir -p "$OUTPUT_DIR"/{class_a,class_b,visualizations,comparisons}
    
    if [ ! -f "$IMAGE_DIR/$TEST_IMAGE" ]; then
        print_error "Test image not found: $IMAGE_DIR/$TEST_IMAGE"
        return 1
    fi
    
    print_success "Test environment ready"
}

start_local_server() {
    print_status "Starting local image server on port $TEMP_PORT"
    python3 -m http.server $TEMP_PORT --directory "$IMAGE_DIR" &
    SERVER_PID=$!
    sleep 2
    
    HOST_IP=$(hostname -I | awk '{print $1}')
    if [ -z "$HOST_IP" ]; then
        HOST_IP="localhost"
    fi
    
    print_success "Server running at http://$HOST_IP:$TEMP_PORT (PID: $SERVER_PID)"
    return 0
}

stop_local_server() {
    if [ ! -z "$SERVER_PID" ]; then
        print_status "Stopping local server (PID: $SERVER_PID)"
        kill $SERVER_PID 2>/dev/null
    fi
}

test_class_a_labeling() {
    print_header "Testing Class A ($CLASS_A) Labeling"
    
    local image_url="http://$HOST_IP:$TEMP_PORT/$TEST_IMAGE"
    local output_file="$OUTPUT_DIR/class_a/${CLASS_A}_result.json"
    
    print_info "Testing area: Left side (points: $POINTS_A)"
    print_info "Class: $CLASS_A"
    
    # SAM2 request for class A in area A
    local request_data="{
        \"imageId\": \"test-class-a\",
        \"imageUrl\": \"$image_url\",
        \"classes\": [\"$CLASS_A\"],
        \"points\": $POINTS_A,
        \"boxes\": [],
        \"imageWidth\": 640,
        \"imageHeight\": 480,
        \"minMaskAreaPercentage\": 0.05
    }"
    
    print_status "Making SAM2 request for Class A"
    
    local response=$(curl -s -X POST \
        -H "Content-Type: application/json" \
        -d "$request_data" \
        "$API_BASE_URL/api/v3/sam/inference/")
    
    if python3 -c "import json; json.loads('$response')" 2>/dev/null; then
        echo "$response" > "$output_file"
        local shapes_count=$(echo "$response" | python3 -c "import sys, json; data=json.load(sys.stdin); print(len(data.get('shapes', [])))" 2>/dev/null || echo "0")
        print_success "Class A labeling completed - $shapes_count shapes detected"
        echo "$output_file"
        return 0
    else
        print_error "Class A labeling failed"
        echo "$response" | head -100
        return 1
    fi
}

test_class_b_labeling() {
    print_header "Testing Class B ($CLASS_B) Labeling"
    
    local image_url="http://$HOST_IP:$TEMP_PORT/$TEST_IMAGE"
    local output_file="$OUTPUT_DIR/class_b/${CLASS_B}_result.json"
    
    print_info "Testing area: Right side (points: $POINTS_B)"
    print_info "Class: $CLASS_B"
    
    # SAM2 request for class B in area B
    local request_data="{
        \"imageId\": \"test-class-b\",
        \"imageUrl\": \"$image_url\",
        \"classes\": [\"$CLASS_B\"],
        \"points\": $POINTS_B,
        \"boxes\": [],
        \"imageWidth\": 640,
        \"imageHeight\": 480,
        \"minMaskAreaPercentage\": 0.05
    }"
    
    print_status "Making SAM2 request for Class B"
    
    local response=$(curl -s -X POST \
        -H "Content-Type: application/json" \
        -d "$request_data" \
        "$API_BASE_URL/api/v3/sam/inference/")
    
    if python3 -c "import json; json.loads('$response')" 2>/dev/null; then
        echo "$response" > "$output_file"
        local shapes_count=$(echo "$response" | python3 -c "import sys, json; data=json.load(sys.stdin); print(len(data.get('shapes', [])))" 2>/dev/null || echo "0")
        print_success "Class B labeling completed - $shapes_count shapes detected"
        echo "$output_file"
        return 0
    else
        print_error "Class B labeling failed"
        echo "$response" | head -100
        return 1
    fi
}

visualize_individual_results() {
    local class_name=$1
    local result_file=$2
    
    if [ ! -f "$result_file" ]; then
        print_error "Result file not found: $result_file"
        return 1
    fi
    
    print_status "Visualizing $class_name results"
    
    local output_image="$OUTPUT_DIR/visualizations/${class_name}_individual.jpg"
    
    python3 "$(dirname "$0")/visualize_response.py" \
        --response-file "$result_file" \
        --save \
        --output "$output_image"
    
    if [ $? -eq 0 ]; then
        print_success "Visualization saved: $output_image"
        return 0
    else
        print_error "Visualization failed for $class_name"
        return 1
    fi
}

create_combined_visualization() {
    print_header "Creating Combined Class Visualization"
    
    local class_a_file="$OUTPUT_DIR/class_a/${CLASS_A}_result.json"
    local class_b_file="$OUTPUT_DIR/class_b/${CLASS_B}_result.json"
    
    if [ ! -f "$class_a_file" ] || [ ! -f "$class_b_file" ]; then
        print_error "Missing result files for combined visualization"
        return 1
    fi
    
    # Create Python script for combined visualization
    cat > "$OUTPUT_DIR/create_combined_viz.py" << 'EOF'
import json
import cv2
import numpy as np
import requests
from typing import Dict, List, Any

def load_json(file_path):
    with open(file_path, 'r') as f:
        return json.load(f)

def download_image(image_url):
    response = requests.get(image_url, timeout=30)
    response.raise_for_status()
    image_array = np.asarray(bytearray(response.content), dtype=np.uint8)
    return cv2.imdecode(image_array, cv2.IMREAD_COLOR)

def draw_shapes(image, shapes, color_map):
    result = image.copy()
    
    for shape in shapes:
        if shape.get('type') == 'polygon' and 'points' in shape:
            class_name = shape.get('className', 'unknown')
            points = []
            for point in shape['points']:
                points.append([int(point['x']), int(point['y'])])
            
            if len(points) > 2:
                points_array = np.array(points, dtype=np.int32)
                color = color_map.get(class_name, (255, 255, 0))
                
                # Draw semi-transparent fill
                overlay = result.copy()
                cv2.fillPoly(overlay, [points_array], color)
                result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
                
                # Draw border
                cv2.polylines(result, [points_array], True, (255, 255, 255), 2)
                
                # Add label
                center_x = int(np.mean(points_array[:, 0]))
                center_y = int(np.mean(points_array[:, 1]))
                cv2.putText(result, class_name, (center_x-30, center_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    return result

def check_overlap(shapes_a, shapes_b):
    overlaps = []
    
    for i, shape_a in enumerate(shapes_a):
        if shape_a.get('type') != 'polygon':
            continue
            
        points_a = [[int(p['x']), int(p['y'])] for p in shape_a['points']]
        poly_a = np.array(points_a, dtype=np.int32)
        
        for j, shape_b in enumerate(shapes_b):
            if shape_b.get('type') != 'polygon':
                continue
                
            points_b = [[int(p['x']), int(p['y'])] for p in shape_b['points']]
            poly_b = np.array(points_b, dtype=np.int32)
            
            # Create masks for overlap detection
            mask_a = np.zeros((480, 640), dtype=np.uint8)
            mask_b = np.zeros((480, 640), dtype=np.uint8)
            
            cv2.fillPoly(mask_a, [poly_a], 255)
            cv2.fillPoly(mask_b, [poly_b], 255)
            
            # Check for overlap
            overlap = cv2.bitwise_and(mask_a, mask_b)
            overlap_area = np.sum(overlap > 0)
            
            if overlap_area > 0:
                total_area = np.sum((mask_a > 0) | (mask_b > 0))
                overlap_percentage = (overlap_area / total_area) * 100
                overlaps.append({
                    'shape_a': i,
                    'shape_b': j, 
                    'overlap_area': overlap_area,
                    'overlap_percentage': overlap_percentage
                })
    
    return overlaps

# Main execution
if __name__ == "__main__":
    import sys
    
    class_a_file = sys.argv[1]
    class_b_file = sys.argv[2]
    output_path = sys.argv[3]
    
    # Load data
    data_a = load_json(class_a_file)
    data_b = load_json(class_b_file)
    
    # Download image
    image_url = data_a.get('imageUrl') or data_b.get('imageUrl')
    image = download_image(image_url)
    
    # Color mapping
    color_map = {
        'tree': (0, 255, 0),      # Green
        'object': (255, 0, 0),    # Blue
        'person': (0, 0, 255),    # Red
        'default': (255, 255, 0)  # Yellow
    }
    
    # Combine shapes
    all_shapes = data_a.get('shapes', []) + data_b.get('shapes', [])
    
    # Check for overlaps
    overlaps = check_overlap(data_a.get('shapes', []), data_b.get('shapes', []))
    
    # Draw combined visualization
    result_image = draw_shapes(image, all_shapes, color_map)
    
    # Add overlap indicators if any
    if overlaps:
        print(f"⚠️  WARNING: {len(overlaps)} overlaps detected!")
        for overlap in overlaps:
            print(f"   - Class A shape {overlap['shape_a']} overlaps with Class B shape {overlap['shape_b']}")
            print(f"     Overlap: {overlap['overlap_area']} pixels ({overlap['overlap_percentage']:.1f}%)")
    else:
        print("✅ No overlaps detected - classes are properly separated!")
    
    # Create comparison image
    h, w = image.shape[:2]
    comparison = np.zeros((h, w * 2, 3), dtype=np.uint8)
    comparison[:, :w] = image
    comparison[:, w:] = result_image
    
    # Add titles
    cv2.putText(comparison, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "Multi-Class Segmentation", (w + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Draw separator
    cv2.line(comparison, (w, 0), (w, h), (255, 255, 255), 2)
    
    # Save result
    cv2.imwrite(output_path, comparison)
    print(f"Combined visualization saved: {output_path}")
    
    # Return overlap count as exit code
    sys.exit(len(overlaps))
EOF
    
    print_status "Running combined visualization analysis"
    
    local combined_output="$OUTPUT_DIR/comparisons/combined_classes.jpg"
    python3 "$OUTPUT_DIR/create_combined_viz.py" "$class_a_file" "$class_b_file" "$combined_output"
    local overlap_count=$?
    
    if [ $overlap_count -eq 0 ]; then
        print_success "No overlaps detected - classes properly separated!"
    else
        print_error "$overlap_count overlaps detected between classes!"
    fi
    
    return $overlap_count
}

generate_test_report() {
    print_header "Multi-Class Test Report"
    
    echo "📊 Test Configuration:"
    echo "   Image: $TEST_IMAGE"
    echo "   Class A: $CLASS_A (points: $POINTS_A)"
    echo "   Class B: $CLASS_B (points: $POINTS_B)"
    echo "   Output: $OUTPUT_DIR"
    echo
    
    local class_a_count=0
    local class_b_count=0
    
    if [ -f "$OUTPUT_DIR/class_a/${CLASS_A}_result.json" ]; then
        class_a_count=$(python3 -c "import json; data=json.load(open('$OUTPUT_DIR/class_a/${CLASS_A}_result.json')); print(len(data.get('shapes', [])))")
    fi
    
    if [ -f "$OUTPUT_DIR/class_b/${CLASS_B}_result.json" ]; then
        class_b_count=$(python3 -c "import json; data=json.load(open('$OUTPUT_DIR/class_b/${CLASS_B}_result.json')); print(len(data.get('shapes', [])))")
    fi
    
    echo "📈 Results:"
    echo "   Class A ($CLASS_A): $class_a_count shapes detected"
    echo "   Class B ($CLASS_B): $class_b_count shapes detected"
    echo
    
    echo "🖼️  Generated Files:"
    find "$OUTPUT_DIR" -name "*.jpg" -o -name "*.json" | sort
}

cleanup() {
    print_status "Cleaning up..."
    stop_local_server
}

# --- Main Execution ---

main() {
    trap cleanup EXIT INT TERM
    
    print_header "Multi-Class Labeling Test"
    print_info "Testing non-overlapping class labeling behavior"
    echo
    
    # Setup
    if ! setup_test_environment; then
        exit 1
    fi
    
    if ! start_local_server; then
        exit 1
    fi
    
    local success_count=0
    local total_tests=4
    
    # Test Class A
    print_status "Step 1: Testing Class A labeling"
    if class_a_result=$(test_class_a_labeling); then
        ((success_count++))
        # Visualize Class A
        visualize_individual_results "class_a" "$class_a_result"
    fi
    
    # Test Class B
    print_status "Step 2: Testing Class B labeling" 
    if class_b_result=$(test_class_b_labeling); then
        ((success_count++))
        # Visualize Class B
        visualize_individual_results "class_b" "$class_b_result"
    fi
    
    # Combined analysis
    print_status "Step 3: Analyzing class separation"
    if create_combined_visualization; then
        ((success_count++))
        print_success "Classes are properly separated - no unwanted overlap!"
    else
        print_error "Classes overlap detected - this needs investigation!"
    fi
    
    # Generate report
    print_status "Step 4: Generating test report"
    generate_test_report
    ((success_count++))
    
    print_success "Multi-class test completed! ($success_count/$total_tests steps successful)"
}

# Run main function
main "$@"