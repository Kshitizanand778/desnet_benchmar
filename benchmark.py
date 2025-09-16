"""
DenseNet-121 Benchmarking Script
 Uses synthetic data for profiling
 Collects RAM, VRAM, CPU/GPU utilization, latency, throughput, model loading time
 Logs to TensorBoard and CSV
 Hooks for optimizations and accuracy measurement
"""
import os
import time
import csv
import torch
import psutil
import torchvision.models as models
from torch.profiler import profile, record_function, ProfilerActivity
from torch.utils.tensorboard import SummaryWriter
from typing import List, Dict, Any

BATCH_SIZES = [1, 4, 8, 16, 32]
RESULTS_DIR = os.environ.get("RESULTS_DIR", "../results")
LOGS_DIR = os.environ.get("LOGS_DIR", "../logs/tensorboard")
CSV_PATH = os.path.join(RESULTS_DIR, "benchmark_results.csv")

def get_synthetic_data(batch_size: int, device: str) -> torch.Tensor:
	return torch.randn(batch_size, 3, 224, 224, device=device)

def get_ram_usage_mb() -> float:
	return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2

def get_vram_usage_mb() -> float:
	if torch.cuda.is_available():
		return torch.cuda.memory_allocated() / 1024 ** 2
	return 0.0

def get_peak_vram_usage_mb() -> float:
	if torch.cuda.is_available():
		return torch.cuda.max_memory_allocated() / 1024 ** 2
	return 0.0

def get_cpu_utilization_pct() -> float:
	return psutil.cpu_percent(interval=None)

def get_gpu_utilization_pct() -> float:
	# Requires NVIDIA-SMI, fallback to 0 if not available
	try:
		import subprocess
		result = subprocess.run([
			'nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'
		], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
		return float(result.stdout.strip())
	except Exception:
		return 0.0

def benchmark_model(model_variant: str, model, batch_size: int, device: str, writer: SummaryWriter, optimization_technique: str = "baseline") -> Dict[str, Any]:
	# Save model checkpoint
	models_dir = os.path.join(RESULTS_DIR, "models")
	os.makedirs(models_dir, exist_ok=True)
	checkpoint_path = os.path.join(models_dir, f"{model_variant}_bs{batch_size}.pt")
	try:
		if hasattr(model, 'state_dict'):
			torch.save(model.state_dict(), checkpoint_path)
		else:
			torch.save(model, checkpoint_path)
	except Exception as e:
		print(f"Warning: Could not save model checkpoint for {model_variant} batch {batch_size}: {e}")
	# Model loading time
	start_load = time.time()
	model.to(device)
	model.eval()
	load_time = (time.time() - start_load) * 1000

	# Synthetic data
	inputs = get_synthetic_data(batch_size, device)

	# Warmup
	with torch.no_grad():
		for _ in range(5):
			_ = model(inputs)

	# Profiling
	with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
		with record_function("model_inference"):
			start = time.time()
			with torch.no_grad():
				outputs = model(inputs)
			latency = (time.time() - start) * 1000

	# Throughput
	throughput = batch_size / (latency / 1000)

	# Memory and utilization
	ram_usage = get_ram_usage_mb()
	vram_usage = get_vram_usage_mb()
	peak_vram = get_peak_vram_usage_mb()
	cpu_util = get_cpu_utilization_pct()
	gpu_util = get_gpu_utilization_pct()

	# Model size
	model_size_mb = sum(p.numel() for p in model.parameters()) * 4 / 1024 ** 2

	# Accuracy metrics (synthetic data, so not meaningful)
	accuracy_top1 = 0.0
	accuracy_top5 = 0.0

	# TensorBoard logging
	writer.add_scalar(f"{model_variant}/latency_ms", latency, batch_size)
	writer.add_scalar(f"{model_variant}/throughput", throughput, batch_size)
	writer.add_scalar(f"{model_variant}/ram_usage_mb", ram_usage, batch_size)
	writer.add_scalar(f"{model_variant}/vram_usage_mb", vram_usage, batch_size)
	writer.add_scalar(f"{model_variant}/peak_vram_mb", peak_vram, batch_size)
	writer.add_scalar(f"{model_variant}/cpu_utilization_pct", cpu_util, batch_size)
	writer.add_scalar(f"{model_variant}/gpu_utilization_pct", gpu_util, batch_size)

	# Profiling report
	prof.export_chrome_trace(os.path.join(RESULTS_DIR, f"profiles/{model_variant}_bs{batch_size}.json"))

	return {
		"model_variant": model_variant,
		"batch_size": batch_size,
		"device": device,
		"ram_usage_mb": round(ram_usage, 2),
		"vram_usage_mb": round(vram_usage, 2),
		"peak_vram_mb": round(peak_vram, 2),
		"cpu_utilization_pct": round(cpu_util, 2),
		"gpu_utilization_pct": round(gpu_util, 2),
		"latency_ms": round(latency, 2),
		"throughput_samples_sec": round(throughput, 2),
		"accuracy_top1": accuracy_top1,
		"accuracy_top5": accuracy_top5,
		"model_size_mb": round(model_size_mb, 2),
		"optimization_technique": optimization_technique,
		"model_loading_time_ms": round(load_time, 2)
	}

def main():
		# Quantization (CPU only)
		if device == "cpu":
			quant_model = models.densenet121(weights=None)
			quant_model.eval()
			quant_model.qconfig = torch.ao.quantization.get_default_qconfig('fbgemm')
			torch.ao.quantization.prepare(quant_model, inplace=True)
			# Calibrate with synthetic data
			for _ in range(5):
				quant_model(get_synthetic_data(batch_size, device))
			torch.ao.quantization.convert(quant_model, inplace=True)
			res_quant = benchmark_model(
				model_variant="densenet121_quantized",
				model=quant_model,
				batch_size=batch_size,
				device=device,
				writer=writer,
				optimization_technique="quantization"
			)
			results.append(res_quant)
	os.makedirs(RESULTS_DIR, exist_ok=True)
	os.makedirs(os.path.join(RESULTS_DIR, "profiles"), exist_ok=True)
	os.makedirs(LOGS_DIR, exist_ok=True)
	device = "cuda" if torch.cuda.is_available() else "cpu"
	writer = SummaryWriter(LOGS_DIR)


	results = []
	for batch_size in BATCH_SIZES:
		# Baseline
		model = models.densenet121(weights=None)
		res = benchmark_model(
			model_variant="densenet121",
			model=model,
			batch_size=batch_size,
			device=device,
			writer=writer,
			optimization_technique="baseline"
		)
		results.append(res)

		# Mixed Precision
		if device == "cuda":
			class AMPWrapper(torch.nn.Module):
				def __init__(self, model):
					super().__init__()
					self.model = model
				def forward(self, x):
					with torch.cuda.amp.autocast():
						return self.model(x)
			amp_model = AMPWrapper(models.densenet121(weights=None)).to(device)
			res_amp = benchmark_model(
				model_variant="densenet121_amp",
				model=amp_model,
				batch_size=batch_size,
				device=device,
				writer=writer,
				optimization_technique="mixed_precision"
			)
			results.append(res_amp)

		# TorchScript
		ts_model = models.densenet121(weights=None).to(device)
		ts_model.eval()
		example_input = get_synthetic_data(batch_size, device)
		scripted_model = torch.jit.trace(ts_model, example_input)
		res_ts = benchmark_model(
			model_variant="densenet121_torchscript",
			model=scripted_model,
			batch_size=batch_size,
			device=device,
			writer=writer,
			optimization_technique="torchscript"
		)
		results.append(res_ts)

	# Save results to CSV
	csv_columns = [
		"model_variant", "batch_size", "device", "ram_usage_mb", "vram_usage_mb", "peak_vram_mb",
		"cpu_utilization_pct", "gpu_utilization_pct", "latency_ms", "throughput_samples_sec",
		"accuracy_top1", "accuracy_top5", "model_size_mb", "optimization_technique", "model_loading_time_ms"
	]
	with open(CSV_PATH, "w", newline="") as csvfile:
		writer_csv = csv.DictWriter(csvfile, fieldnames=csv_columns)
		writer_csv.writeheader()
		for row in results:
			writer_csv.writerow({col: row.get(col, "") for col in csv_columns})

	print(f"Benchmarking complete. Results saved to {CSV_PATH}")

	# Print summary to console with key findings
	print("\n=== Benchmark Summary ===")
	for row in results:
		print(f"{row['model_variant']} | batch_size={row['batch_size']} | device={row['device']} | latency={row['latency_ms']} ms | throughput={row['throughput_samples_sec']} samples/sec | RAM={row['ram_usage_mb']} MB | VRAM={row['vram_usage_mb']} MB | Peak VRAM={row['peak_vram_mb']} MB | CPU={row['cpu_utilization_pct']}% | GPU={row['gpu_utilization_pct']}% | Model Load={row['model_loading_time_ms']} ms | opt={row['optimization_technique']}")
	print("========================\n")

if __name__ == "__main__":
	main()
