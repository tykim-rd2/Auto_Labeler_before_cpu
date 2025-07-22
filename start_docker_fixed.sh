#!/bin/bash

# Fixed Docker startup script for Auto Labeler API v0.03
# Resolves ASGI module import issues

echo "Starting Auto Labeler API v0.03 with fixed configuration..."

# Stop and remove existing container if it exists
echo "Cleaning up existing containers..."
docker stop auto_labeler_v3 2>/dev/null || true
docker rm auto_labeler_v3 2>/dev/null || true

# Verify paths exist
if [ ! -d "/home/ailab/workspace/tykim/project/Auto_Labeler/" ]; then
    echo "ERROR: Project directory not found: /home/ailab/workspace/tykim/project/Auto_Labeler/"
    echo "Please update the path in this script to match your actual project location"
    echo "Current alternatives to check:"
    echo "   - $(pwd)"
    exit 1
fi

# Create cache directory if it doesn't exist
mkdir -p "$(pwd)/cache/images"

echo "Project paths:"
echo "   - Host project: /home/ailab/workspace/tykim/project/Auto_Labeler/"
echo "   - Container working dir: /app"
echo "   - Cache: $(pwd)/cache"

# Fixed Docker run command with proper path configuration
docker run -it -d \
  --name auto_labeler_v3 \
  --hostname auto-labeler \
  --ipc=host \
  --gpus all \
  -p 8000:8000 \
  --workdir /app \
  --volume /DATA/:/DATA/:ro \
  --volume /home/ailab/workspace/tykim/project/Auto_Labeler/:/app \
  --volume /home/ailab/workspace/tykim/project/Auto_Labeler/src/models/sam2/checkpoints:/app/src/models/sam2/checkpoints:ro \
  --volume /home/ailab/workspace/tykim/project/Auto_Labeler/src/models/sam2/sam2/configs:/app/src/models/sam2/sam2/configs:ro \
  --volume "$(pwd)/cache:/app/cache" \
  --env PYTHONPATH=/app \
  --env PYTHONUNBUFFERED=1 \
  --env PYTHONDONTWRITEBYTECODE=1 \
  --env CUDA_VISIBLE_DEVICES=0 \
  --env NVIDIA_VISIBLE_DEVICES=all \
  --env IMAGE_CACHE_DIR=/app/cache/images \
  --env MAX_CACHE_SIZE_GB=10.0 \
  --env MAX_FILE_SIZE_MB=100.0 \
  --env CACHE_CLEANUP_THRESHOLD=0.8 \
  --env DOWNLOAD_TIMEOUT=60 \
  --env CACHE_ENABLED=true \
  --env API_VERSION=v0.03 \
  --env FASTAPI_ENV=production \
  --restart unless-stopped \
  tykimdocker/auto_labeler_api:gpu-v0.01 \
  sh -c "
    echo 'Container startup diagnostics...'
    echo 'Working directory:' \$(pwd)
    echo 'Python path:' \$PYTHONPATH
    echo 'Files in /app:' && ls -la /app/ | head -10
    echo 'Files in /app/src:' && ls -la /app/src/ | head -10
    echo
    echo 'Python module check:'
    python -c '
import sys
sys.path.insert(0, \"/app\")
print(\"Python path:\", sys.path[:3])
try:
    import src.main
    print(\"SUCCESS: src.main imported successfully\")
    if hasattr(src.main, \"app\"):
        print(\"SUCCESS: FastAPI app found\")
    else:
        print(\"ERROR: FastAPI app not found in src.main\")
        print(\"Available attributes:\", [attr for attr in dir(src.main) if not attr.startswith(\"_\")])
except Exception as e:
    print(\"ERROR: Import error:\", e)
    print(\"Files in src/:\", [f for f in __import__(\"os\").listdir(\"/app/src\") if f.endswith(\".py\")])
'
    echo
    echo 'Starting FastAPI server...'
    cd /app && python -m uvicorn src.main:app --host 0.0.0.0 --port 8000 --log-level info
  "

# Wait a moment for container to start
sleep 3

# Check container status
echo
echo "Container status:"
docker ps -a | grep auto_labeler_v3

echo
echo "Container logs (last 20 lines):"
docker logs --tail 20 auto_labeler_v3

echo
echo "API should be available at:"
echo "   - http://localhost:8000"
echo "   - http://localhost:8000/docs (Swagger UI)"
echo "   - http://localhost:8000/health (Health check)"

echo
echo "Useful commands:"
echo "   docker logs -f auto_labeler_v3          # Follow logs"
echo "   docker exec -it auto_labeler_v3 bash    # Enter container"
echo "   docker stop auto_labeler_v3             # Stop container"