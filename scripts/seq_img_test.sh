#!/bin/bash

# --- Configuration ---
# The local directory containing the images you want to test
IMAGE_DIR="/home/tykim/workspace/project/auto_labeling/data/person_car/test/images"
# The API endpoint
ENDPOINT="http://127.0.0.1:8000/api/v1/image/inference"
# The classes to detect
CLASSES='["car", "person"]'
# Port for the temporary web server
PORT=8080
# --- End Configuration ---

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
sleep 2

# Get the host IP address to build the image URL
# This finds the first non-localhost IP address
HOST_IP=$(hostname -I | awk '{print $1}')
if [ -z "$HOST_IP" ]; then
    echo "Error: Could not determine host IP address."
    exit 1
fi
echo "--- Host IP detected: $HOST_IP ---"
echo "--- Starting API requests... ---"

# Find all image files (jpg, jpeg, png) and loop through them
find "$IMAGE_DIR" -type f \( -iname "*.jpg" -o -iname "*.jpeg" -o -iname "*.png" \) | while read -r image_path; do
  # Get the filename from the full path
  filename=$(basename "$image_path")
  
  # Construct the full URL for the image
  image_url="http://$HOST_IP:$PORT/$filename"
  
  echo -e "\n--- Testing with image: $filename ---"
  
  # Construct the JSON payload, escaping quotes properly
  json_payload="{\"imageUrl\": \"$image_url\", \"classes\": $CLASSES}"
  
  # Send the POST request using curl
  curl -X POST "$ENDPOINT" \
       -H "Content-Type: application/json" \
       -d "$json_payload"
       
  # Add a small delay between requests to avoid overwhelming the server
  sleep 1
done

echo -e "\n\n--- All tests completed. ---"

# The cleanup function will be called automatically on exit 