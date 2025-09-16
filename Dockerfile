# Dockerfile for DenseNet Benchmarking
FROM nvidia/cuda:12.2.0-cudnn8-runtime-ubuntu22.04

# Set working directory
WORKDIR /app

# Install Python 3.10 and uv
RUN apt-get update && \
    apt-get install -y python3.10 python3.10-venv python3-pip curl && \
    curl -Ls https://github.com/astral-sh/uv/releases/latest/download/uv-installer.sh | bash

# Create virtual environment and install dependencies
RUN python3.10 -m venv /venv
ENV VIRTUAL_ENV=/venv
ENV PATH="/venv/bin:$PATH"

# Copy source code
COPY src/ src/
COPY .uv/ .uv/

# Install dependencies using uv
RUN uv pip install --upgrade pip && \
    uv pip install torch torchvision torch-tb-profiler tensorboard psutil

# Expose TensorBoard port
EXPOSE 6006

# Healthcheck: ensure Python and TensorBoard are available
HEALTHCHECK CMD python3.10 -c "import torch; import tensorboard" || exit 1

# Entrypoint
ENTRYPOINT ["python3.10", "src/benchmark.py"]
