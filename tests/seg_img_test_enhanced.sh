#!/bin/bash

# Enhanced Sequential Image Test with Integrated Visualization
# Combines API requests from image_test.sh with automatic segmentation visualization

# --- Configuration ---
# Default configuration (can be overridden via environment variables or command line)
IMAGE_DIR="${IMAGE_DIR:-/home/ailab/workspace/tykim/project/Auto_Labeler/tests}"
API_BASE_URL="${API_BASE_URL:-http://localhost:8000}"
CLASSES="${CLASSES:-[\"tree\", \"object\", \"person\", \"bus\", \"car\"]}"
OUTPUT_DIR="${OUTPUT_DIR:-./test_results_visualized}"
TEMP_PORT="${TEMP_PORT:-8081}"

# API Endpoints
SAM2_ENDPOINT="$API_BASE_URL/api/v3/sam/inference/shapes"
YOLO_ENDPOINT="$API_BASE_URL/api/v2/image/inference/shapes"

# Test configuration
TEST_IMAGES=("proxy.jpg")  # Add more test images as needed
VISUALIZATION_ENABLED=true
SAVE_JSON=true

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

setup_output_directory() {
    print_status "Setting up output directory: $OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR/sam2" "$OUTPUT_DIR/yolo" "$OUTPUT_DIR/visualizations"
}

check_dependencies() {
    print_status "Checking dependencies..."
    
    local missing_deps=()
    
    # Check required commands
    for cmd in curl python3; do
        if ! command -v $cmd &> /dev/null; then
            missing_deps+=($cmd)
        fi
    done
    
    # Check Python packages
    if ! python3 -c "import cv2, numpy, requests" 2>/dev/null; then
        print_error "Required Python packages missing (cv2, numpy, requests)"
        missing_deps+=("python3-opencv python3-numpy python3-requests")
    fi
    
    if [ ${#missing_deps[@]} -ne 0 ]; then
        print_error "Missing dependencies: ${missing_deps[*]}"
        print_info "Install missing dependencies and retry"
        return 1
    fi
    
    print_success "All dependencies available"
    return 0
}

start_local_server() {
    if [ ! -d "$IMAGE_DIR" ]; then
        print_error "Image directory not found: $IMAGE_DIR"
        return 1
    fi
    
    print_status "Starting local image server on port $TEMP_PORT"
    python3 -m http.server $TEMP_PORT --directory "$IMAGE_DIR" &
    SERVER_PID=$!
    sleep 2
    
    # Get host IP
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

test_api_health() {
    print_status "Testing API health..."
    
    local health_response=$(curl -s "$API_BASE_URL/health" | python3 -c "import sys, json; data=json.load(sys.stdin); print(data.get('status', ''))" 2>/dev/null)
    if [ "$health_response" = "healthy" ]; then
        print_success "API is healthy"
        return 0
    else
        print_error "API health check failed"
        return 1
    fi
}

make_sam2_request() {
    local image_url=$1
    local image_name=$2
    local output_file="$OUTPUT_DIR/sam2/${image_name}_sam2_result.json"
    
    print_status "Making SAM2 request for $image_name"
    
    # SAM2 request with points
    local request_data='{
        "imageId": "'$image_name'",
        "imageUrl": "'$image_url'",
        "classes": '$CLASSES',
        "points": [{"x": 200, "y": 200}, {"x": 400, "y": 300}],
        "boxes": [],
        "imageWidth": 640,
        "imageHeight": 480,
        "minMaskAreaPercentage": 0.1
    }'
    
    local response=$(curl -s -X POST \
        -H "Content-Type: application/json" \
        -d "$request_data" \
        "$SAM2_ENDPOINT")
    
    if python3 -c "import json; json.loads('$response')" 2>/dev/null; then
        echo "$response" > "$output_file"
        local shapes_count=$(echo "$response" | python3 -c "import sys, json; data=json.load(sys.stdin); print(len(data.get('shapes', [])))" 2>/dev/null || echo "0")
        print_success "SAM2 request completed - $shapes_count shapes detected"
        echo "$output_file"
        return 0
    else
        print_error "SAM2 request failed"
        echo "$response" | head -200
        return 1
    fi
}

make_yolo_request() {
    local image_url=$1
    local image_name=$2
    local output_file="$OUTPUT_DIR/yolo/${image_name}_yolo_result.json"
    
    print_status "Making YOLO request for $image_name"
    
    # YOLO request
    local request_data='{
        "imageId": "'$image_name'",
        "imageUrl": "'$image_url'",
        "classes": '$CLASSES',
        "shapes": [],
        "marks": [],
        "imageWidth": 640,
        "imageHeight": 480
    }'
    
    local response=$(curl -s -X POST \
        -H "Content-Type: application/json" \
        -d "$request_data" \
        "$YOLO_ENDPOINT")
    
    if python3 -c "import json; json.loads('$response')" 2>/dev/null; then
        echo "$response" > "$output_file"
        local shapes_count=$(echo "$response" | python3 -c "import sys, json; data=json.load(sys.stdin); print(len(data.get('shapes', [])))" 2>/dev/null || echo "0")
        local processing_time=$(echo "$response" | python3 -c "import sys, json; data=json.load(sys.stdin); print(data.get('processing_times', {}).get('total_duration_ms', 'N/A'))" 2>/dev/null || echo "N/A")
        print_success "YOLO request completed - $shapes_count shapes detected (${processing_time}ms)"
        echo "$output_file"
        return 0
    else
        print_error "YOLO request failed"
        echo "$response" | head -200
        return 1
    fi
}

visualize_result() {
    local result_file=$1
    local api_type=$2
    local image_name=$3
    
    if [ ! -f "$result_file" ]; then
        print_error "Result file not found: $result_file"
        return 1
    fi
    
    print_status "Visualizing $api_type result for $image_name"
    
    local output_image="$OUTPUT_DIR/visualizations/${image_name}_${api_type}_visualization.jpg"
    
    # Use the existing visualization script
    python3 "$(dirname "$0")/visualize_response.py" \
        --response-file "$result_file" \
        --save \
        --output "$output_image"
    
    if [ $? -eq 0 ]; then
        print_success "Visualization saved: $output_image"
        return 0
    else
        print_error "Visualization failed"
        return 1
    fi
}

process_single_image() {
    local image_file=$1
    local image_name="${image_file%.*}"
    local image_url="http://$HOST_IP:$TEMP_PORT/$image_file"
    
    print_header "Processing: $image_file"
    print_info "Image URL: $image_url"
    
    local results=()
    local success_count=0
    
    # Test SAM2 API
    if sam2_result=$(make_sam2_request "$image_url" "$image_name"); then
        results+=("sam2:$sam2_result")
        ((success_count++))
        
        # Visualize SAM2 result
        if [ "$VISUALIZATION_ENABLED" = true ]; then
            visualize_result "$sam2_result" "sam2" "$image_name"
        fi
    fi
    
    # Test YOLO API  
    if yolo_result=$(make_yolo_request "$image_url" "$image_name"); then
        results+=("yolo:$yolo_result")
        ((success_count++))
        
        # Visualize YOLO result
        if [ "$VISUALIZATION_ENABLED" = true ]; then
            visualize_result "$yolo_result" "yolo" "$image_name"
        fi
    fi
    
    print_info "Completed $success_count/2 API tests for $image_file"
    return 0
}

generate_summary() {
    print_header "Test Summary"
    
    local sam2_count=$(find "$OUTPUT_DIR/sam2" -name "*.json" | wc -l)
    local yolo_count=$(find "$OUTPUT_DIR/yolo" -name "*.json" | wc -l)
    local viz_count=$(find "$OUTPUT_DIR/visualizations" -name "*.jpg" | wc -l)
    
    echo "📊 Results:"
    echo "   SAM2 results: $sam2_count"
    echo "   YOLO results: $yolo_count"
    echo "   Visualizations: $viz_count"
    echo "   Output directory: $OUTPUT_DIR"
    
    if [ $viz_count -gt 0 ]; then
        echo
        echo "🖼️  Visualization files:"
        find "$OUTPUT_DIR/visualizations" -name "*.jpg" | sort
    fi
}

cleanup() {
    print_status "Cleaning up..."
    stop_local_server
}

# --- Main Execution ---

main() {
    trap cleanup EXIT INT TERM
    
    print_header "Enhanced Sequential Image Test with Visualization"
    print_info "Configuration:"
    echo "   Image Directory: $IMAGE_DIR"
    echo "   API Base URL: $API_BASE_URL"
    echo "   Classes: $CLASSES"
    echo "   Output Directory: $OUTPUT_DIR"
    echo "   Visualization: $VISUALIZATION_ENABLED"
    echo
    
    # Setup
    if ! check_dependencies; then
        exit 1
    fi
    
    setup_output_directory
    
    if ! test_api_health; then
        exit 1
    fi
    
    if ! start_local_server; then
        exit 1
    fi
    
    # Process each test image
    local total_images=${#TEST_IMAGES[@]}
    local processed=0
    
    for image_file in "${TEST_IMAGES[@]}"; do
        if [ -f "$IMAGE_DIR/$image_file" ]; then
            process_single_image "$image_file"
            ((processed++))
        else
            print_error "Image not found: $IMAGE_DIR/$image_file"
        fi
    done
    
    # Generate summary
    generate_summary
    
    print_success "Test completed! Processed $processed/$total_images images"
}

# Command line argument parsing
while [[ $# -gt 0 ]]; do
    case $1 in
        --image-dir)
            IMAGE_DIR="$2"
            shift 2
            ;;
        --api-url)
            API_BASE_URL="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --no-viz)
            VISUALIZATION_ENABLED=false
            shift
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo "Options:"
            echo "  --image-dir DIR     Image directory (default: $IMAGE_DIR)"
            echo "  --api-url URL       API base URL (default: $API_BASE_URL)"
            echo "  --output-dir DIR    Output directory (default: $OUTPUT_DIR)"
            echo "  --no-viz            Disable visualization"
            echo "  --help              Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Run main function
main "$@"