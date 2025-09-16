
# DenseNet Benchmarking & Optimization Suite

## Project Overview
This project benchmarks and optimizes the DenseNet-121 architecture for production deployment. It profiles model performance, applies multiple optimization techniques, containerizes the workflow, and automates benchmarking and logging for reproducible results.

## Setup Instructions
### Prerequisites
- Python 3.10+
- (Optional) Docker Desktop with NVIDIA GPU support
- Bash (for automation script)

### Install Dependencies (Native Python)
```bash
pip install torch torchvision tensorboard psutil
```

### Run Benchmarking (Native Python)
```bash
python src/benchmark.py
```

### Start TensorBoard
```bash
tensorboard --logdir=logs/tensorboard --port=6006
```

### Docker Workflow
1. Build and run with Bash:
    ```bash
    bash build_and_run.sh
    ```
2. View TensorBoard at [http://localhost:6006](http://localhost:6006)

## Usage Guide
- Results are saved in `results/benchmark_results.csv` (see all metrics per batch size and optimization)
- TensorBoard logs in `logs/tensorboard/` (visualize latency, throughput, memory, utilization)
- Profiling reports in `results/profiles/` (Chrome trace format)
- Model checkpoints in `results/models/` (if enabled)

## Optimization Approaches (Detailed Explanations)
- **Mixed Precision:**
   - Uses `torch.cuda.amp` for automatic mixed precision on GPU, reducing memory usage and speeding up inference. This is especially effective for large models and batch sizes. Trade-off: possible minor accuracy loss, but negligible for inference.
- **TorchScript:**
   - Converts the PyTorch model to TorchScript via tracing, enabling faster inference and deployment in production environments. No accuracy loss, but some operations may not be supported if the model uses dynamic control flow.
- **Quantization:**
   - Applies static quantization (using `torch.ao.quantization`) to reduce model size and memory usage, and speed up inference on CPU. Trade-off: can reduce accuracy, but is useful for edge devices and CPU-only deployments.

## Results Summary with Key Insights
- All benchmarks (baseline and optimizations) are saved in CSV and TensorBoard.
- Key findings:
   - Mixed precision and quantization significantly reduce memory usage and latency.
   - TorchScript improves inference speed with no accuracy loss.
   - Quantization is only available for CPU, but is valuable for resource-constrained environments.

## Performance Analysis
- **Latency:** Mixed precision and quantization reduce inference time, especially for larger batch sizes.
- **Memory Usage:** Quantization and mixed precision lower RAM/VRAM usage.
- **Throughput:** TorchScript and mixed precision increase samples/sec processed.
- **Utilization:** GPU utilization is maximized with mixed precision; CPU utilization is improved with quantization.

## Trade-offs Discussion
- **Mixed Precision:** Slight risk of accuracy loss, but major speed/memory gains on GPU.
- **TorchScript:** No accuracy loss, but may not support all PyTorch features.
- **Quantization:** Reduces accuracy, but enables deployment on low-resource devices.

## Known Limitations
- Accuracy metrics are not meaningful with synthetic data (use real validation data for production).
- Quantization only runs on CPU.
- Docker workflow requires NVIDIA GPU and Docker Desktop.

## Future Improvements
- Add real validation dataset for accuracy measurement.
- Support more optimization techniques (e.g., pruning, ONNX export, distillation).
- Extend benchmarking to other architectures and tasks.

## Code Documentation
- All functions include comprehensive docstrings and type hints for clarity and maintainability.
- Inline comments are provided for complex optimization logic and benchmarking steps.
- Example:
   ```python
   def get_synthetic_data(batch_size: int, device: str) -> torch.Tensor:
         """Generate synthetic input tensor for benchmarking."""
         return torch.randn(batch_size, 3, 224, 224, device=device)
   ```
- The codebase is structured for readability and extensibility.
