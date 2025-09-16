#!/bin/bash
# Build and run the entire benchmarking suite

set -e

OUTPUT_DIR=${1:-./results}
GPU_ENABLED=${2:-true}

echo "[Step 1] Building Docker image..."
docker-compose build

echo "[Step 2] Starting containers..."
docker-compose up -d tensorboard

echo "[Step 3] Running benchmarking app..."
docker-compose up --no-deps app

echo "[Step 4] Waiting for benchmarking to complete..."
while [ ! -f "$OUTPUT_DIR/benchmark_results.csv" ]; do
    sleep 5
done

echo "[Step 5] Displaying results summary:"
head -n 10 "$OUTPUT_DIR/benchmark_results.csv"

echo "[Step 6] TensorBoard is available at http://localhost:6006"

echo "[Done] All results and logs are in $OUTPUT_DIR and ./logs/tensorboard."
