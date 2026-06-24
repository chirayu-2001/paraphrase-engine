"""Performance benchmarking: latency, memory, throughput, model disk size."""
import gc
import logging
import os
import time
from typing import Callable

import psutil

from configs import inference as config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def benchmark_latency(
    model,
    text: str,
    n_warmup: int = None,
    n_runs: int = None,
) -> dict:
    """
    Benchmark model latency over multiple runs.

    Args:
        model: Object with a .paraphrase(text) → dict method.
        text: Input text to use for benchmarking.
        n_warmup: Warm-up runs (not timed). Defaults to config.WARMUP_RUNS.
        n_runs: Timed runs. Defaults to config.BENCHMARK_RUNS.

    Returns:
        dict with mean, median (p50), p95, p99, min, max latency in ms,
        whether p95 meets the target, and the target value.
    """
    import numpy as np

    n_warmup = n_warmup if n_warmup is not None else config.WARMUP_RUNS
    n_runs = n_runs if n_runs is not None else config.BENCHMARK_RUNS

    logger.info("Benchmarking latency (%d warmup + %d timed runs)...", n_warmup, n_runs)

    for _ in range(n_warmup):
        model.paraphrase(text)

    latencies = [model.paraphrase(text)["latency_ms"] for _ in range(n_runs)]
    arr = np.array(latencies)

    return {
        "latency_mean_ms": round(float(np.mean(arr)), 2),
        "latency_median_ms": round(float(np.median(arr)), 2),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(arr, 99)), 2),
        "latency_min_ms": round(float(np.min(arr)), 2),
        "latency_max_ms": round(float(np.max(arr)), 2),
        "n_runs": n_runs,
        "meets_target": float(np.percentile(arr, 95)) < config.LATENCY_TARGET_MS,
        "latency_target_ms": config.LATENCY_TARGET_MS,
    }


def measure_memory_usage(model_loader: Callable, test_text: str = None) -> dict:
    """
    Measure RSS memory footprint of loading and running a model.

    Args:
        model_loader: A callable that loads and returns the model object.
        test_text: Optional text to run for peak inference memory.

    Returns:
        dict with baseline_memory_mb, model_memory_mb, peak_inference_memory_mb.
    """
    process = psutil.Process(os.getpid())
    gc.collect()

    baseline_mb = process.memory_info().rss / (1024 ** 2)
    model = model_loader()
    after_load_mb = process.memory_info().rss / (1024 ** 2)
    model_memory_mb = after_load_mb - baseline_mb

    peak_inference_mb = after_load_mb
    if test_text:
        model.paraphrase(test_text)
        peak_inference_mb = process.memory_info().rss / (1024 ** 2)

    return {
        "baseline_memory_mb": round(baseline_mb, 1),
        "model_memory_mb": round(model_memory_mb, 1),
        "peak_inference_memory_mb": round(peak_inference_mb - baseline_mb, 1),
    }


def measure_model_disk_size(model_dir: str) -> dict:
    """
    Measure total disk size of model files in a directory.

    Returns:
        dict with total_size_mb and per-file sizes sorted by size descending.
    """
    if not os.path.exists(model_dir):
        return {"total_size_mb": 0, "files": {}}

    file_sizes = {}
    total_mb = 0.0
    for fname in os.listdir(model_dir):
        fpath = os.path.join(model_dir, fname)
        if os.path.isfile(fpath):
            size_mb = os.path.getsize(fpath) / (1024 ** 2)
            file_sizes[fname] = round(size_mb, 2)
            total_mb += size_mb

    return {
        "total_size_mb": round(total_mb, 1),
        "files": dict(sorted(file_sizes.items(), key=lambda x: -x[1])),
    }


def measure_throughput(model, texts: list, duration_seconds: int = 30) -> dict:
    """
    Measure throughput: paragraphs processed per second.

    Runs inference repeatedly for duration_seconds, cycling through texts.

    Returns:
        dict with paragraphs_per_second, total_paragraphs, total_time_seconds.
    """
    if not texts:
        return {"paragraphs_per_second": 0, "total_paragraphs": 0, "total_time_seconds": 0}

    logger.info("Measuring throughput over %ds...", duration_seconds)

    count = 0
    start = time.perf_counter()
    deadline = start + duration_seconds
    idx = 0

    while time.perf_counter() < deadline:
        model.paraphrase(texts[idx % len(texts)])
        count += 1
        idx += 1

    elapsed = time.perf_counter() - start

    return {
        "paragraphs_per_second": round(count / elapsed, 3) if elapsed > 0 else 0,
        "total_paragraphs": count,
        "total_time_seconds": round(elapsed, 1),
    }
