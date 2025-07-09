#!/bin/bash

# --- Configuration ---
# The local directory containing the images you want to test
IMAGE_DIR="/home/tykim/workspace/project/auto_labeling/data/extracted_unpaved_test_v1"
# The API endpoint
ENDPOINT="http://127.0.0.1:8000/api/v2/image/inference"
# The classes to detect
CLASSES='["tree", "unpaved", "other"]'
# Port for the temporary web server
PORT=8080
# Output format: "standard" or "shapes"
OUTPUT_FORMAT="shapes"
# Results directory
RESULTS_DIR="./test_results"
# --- End Configuration ---

# Create results directory if it doesn't exist
mkdir -p "$RESULTS_DIR"

# Check if the image directory exists
if [ ! -d "$IMAGE_DIR" ]; then
  echo "Error: Image directory not found at $IMAGE_DIR"
  exit 1
fi

# Function to stop the server
cleanup() {
  echo -e "\n\n--- Cleaning up and stopping the web server (PID: $SERVER_PID) ---"
  kill $SERVER_PID
  exit
}

# Trap script exit (Ctrl+C, etc.) to call the cleanup function
trap cleanup INT TERM EXIT

# Start a simple web server in the background to serve the images
echo "--- Starting temporary web server on port $PORT ---"
# The server will run in the image directory
python3 -m http.server $PORT --directory "$IMAGE_DIR" &
SERVER_PID=$!
# Wait a moment for the server to start
sleep 1

# Get the host IP address to build the image URL
# This finds the first non-localhost IP address
HOST_IP=$(hostname -I | awk '{print $1}')
if [ -z "$HOST_IP" ]; then
    echo "Error: Could not determine host IP address."
    exit 1
fi
echo "--- Host IP detected: $HOST_IP ---"
echo "--- Output format: $OUTPUT_FORMAT ---"
echo "--- Starting API requests... ---"

# Counter for tracking progress
COUNTER=0
TOTAL_IMAGES=$(find "$IMAGE_DIR" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | wc -l)

# Find all image files (jpg, jpeg, png) and loop through them
find "$IMAGE_DIR" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | while read -r image_path; do
  # Get the filename from the full path
  filename=$(basename "$image_path")
  
  # Construct the full URL for the image
  image_url="http://$HOST_IP:$PORT/$filename"
  
  COUNTER=$((COUNTER + 1))
  echo -e "\n--- Testing with image: $filename ($COUNTER/$TOTAL_IMAGES) ---"
  
  # Construct the JSON payload with outputFormat
  json_payload="{\"imageUrl\": \"$image_url\", \"classes\": $CLASSES, \"outputFormat\": \"$OUTPUT_FORMAT\"}"
  
  # Create output filename
  output_filename="${filename%.*}_result.json"
  output_path="$RESULTS_DIR/$output_filename"
  
  # Send the POST request using curl and save response to file
  echo "Sending request to $ENDPOINT..."
  response=$(curl -s -X POST "$ENDPOINT" \
       -H "Content-Type: application/json" \
       -d "$json_payload")
  
  # Save response to file
  echo "$response" > "$output_path"
  
  # Check if response contains shapes data
  if echo "$response" | grep -q '"shapes"'; then
    shapes_count=$(echo "$response" | jq -r '.shapes | length' 2>/dev/null || echo "N/A")
    echo "✅ Shapes format response received - $shapes_count shapes detected"
  elif echo "$response" | grep -q '"detections"'; then
    detections_count=$(echo "$response" | jq -r '.detections | length' 2>/dev/null || echo "N/A")
    echo "✅ Standard format response received - $detections_count detections"
  else
    echo "❌ Unexpected response format"
    echo "Response preview: ${response:0:200}..."
  fi
  
  # Show processing times if available
  if echo "$response" | grep -q '"processing_times"'; then
    total_time=$(echo "$response" | jq -r '.processing_times.total_duration_ms' 2>/dev/null || echo "N/A")
    inference_time=$(echo "$response" | jq -r '.processing_times.inference_ms' 2>/dev/null || echo "N/A")
    echo "   ⏱️  Total: ${total_time}ms, Inference: ${inference_time}ms"
  fi
  
  echo "   📁 Result saved to: $output_path"
       
  # Add a small delay between requests to avoid overwhelming the server
  sleep 1
done

echo -e "\n\n--- All tests completed. ---"
echo "📊 Results saved in: $RESULTS_DIR"
echo "📈 Performance log: ./src/test_results/performance_log.csv"

# Show summary
echo -e "\n--- Summary ---"
successful_tests=$(find "$RESULTS_DIR" -name "*_result.json" | wc -l)
echo "✅ Successful tests: $successful_tests"
echo "📁 Total result files: $(find "$RESULTS_DIR" -name "*_result.json" | wc -l)"

# The cleanup function will be called automatically on exit 