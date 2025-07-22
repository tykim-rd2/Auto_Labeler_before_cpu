#!/bin/bash
# Optimized startup script for Auto Labeler API v0.03

set -e

echo "Starting Auto Labeler API v0.03..."
echo "Environment: $FASTAPI_ENV"
echo "Workers: $WORKERS"
echo "Cache enabled: $CACHE_ENABLED"
echo "GPU visible devices: $CUDA_VISIBLE_DEVICES"

# Check GPU availability
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Status:"
    nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader,nounits
else
    echo "WARNING: nvidia-smi not available, running in CPU mode"
fi

# Create required directories
mkdir -p "$IMAGE_CACHE_DIR"
mkdir -p "$LOG_DIR"
mkdir -p /app/src/test_results

# Check SAM2 model availability
SAM2_MODEL_PATH="/app/src/models/sam2/checkpoints/sam2.1_hiera_large.pt"
if [ ! -f "$SAM2_MODEL_PATH" ]; then
    echo "WARNING: SAM2 model not found at $SAM2_MODEL_PATH"
    echo "Please ensure the model is downloaded or mounted"
fi

# Verify API structure
echo "Verifying refactored API structure..."
if [ -d "/app/src/api/v3/utils" ]; then
    echo "SUCCESS: V3 utils module found"
else
    echo "ERROR: V3 utils module missing"
fi

# Check critical files
CRITICAL_FILES=(
    "/app/src/main.py"
    "/app/src/model_loader.py"
    "/app/src/api/v3/endpoints/sam2_inference.py"
    "/app/src/api/v3/utils/sam2_predictor.py"
)

for file in "${CRITICAL_FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "SUCCESS: $file"
    else:
        echo "ERROR: Missing: $file"
    fi
done

# Set optimal GPU settings if available
if [ -n "$CUDA_VISIBLE_DEVICES" ] && [ "$CUDA_VISIBLE_DEVICES" != "-1" ]; then
    export TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6;8.9;9.0"
    export CUDA_LAUNCH_BLOCKING=0
    export CUDA_CACHE_DISABLE=0
    echo "GPU acceleration enabled"
fi

# Performance tuning
export OMP_NUM_THREADS=$(nproc)
export MKL_NUM_THREADS=$(nproc)
export NUMEXPR_NUM_THREADS=$(nproc)

echo "System Configuration:"
echo "   - CPUs: $(nproc)"
echo "   - Memory: $(free -h | awk '/^Mem:/ {print $2}')"
echo "   - OMP Threads: $OMP_NUM_THREADS"
echo "   - Python Path: $PYTHONPATH"

# Health check before start
echo "Pre-startup health check..."
python -c "
import sys
import torch
print(f'Python: {sys.version}')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA Version: {torch.version.cuda}')
    print(f'GPU Count: {torch.cuda.device_count()}')
    print(f'GPU Name: {torch.cuda.get_device_name(0)}')
"

# Start the application
echo "Starting FastAPI server..."
echo "Server will be available at http://0.0.0.0:8000"
echo "API docs at http://0.0.0.0:8000/docs"

exec uvicorn src.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers "$WORKERS" \
    --worker-class uvicorn.workers.UvicornWorker \
    --access-log \
    --log-level "$LOG_LEVEL" \
    --loop uvloop \
    --http httptools