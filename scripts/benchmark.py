"""Performance benchmarks — raw BMP loading vs parquet cached loading.

Measures:
    1. Single sample latency (__getitem__ timing)
    2. Full dataset iteration (all samples)
    3. DataLoader throughput (batched, with workers)
    4. Peak memory usage
    5. Preprocessing time (Ray parallel)

Usage:
    python scripts/benchmark.py

Requires:
    - Raw dataset at data/raw/IRIS and FINGERPRINT DATASET/
    - Parquet cache at data/processed/ (run `python scripts/preprocess.py` first)
"""

import gc
import logging
import os
import statistics
import sys
import time
import tracemalloc

sys.path.append(".")

from pathlib import Path

import yaml
from torch.utils.data import DataLoader

from src.multimodal_biometrics.data.dataset import MultimodalBiometricDataset
from src.multimodal_biometrics.data.parquet_cache import cache_exists

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def benchmark_single_sample(dataset: MultimodalBiometricDataset, num_trials: int = 50) -> dict:
    """Time individual __getitem__ calls."""
    times = []
    n = len(dataset)
    for i in range(num_trials):
        idx = i % n
        start = time.perf_counter()
        _ = dataset[idx]
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return {
        "mean_ms": statistics.mean(times) * 1000,
        "median_ms": statistics.median(times) * 1000,
        "std_ms": statistics.stdev(times) * 1000 if len(times) > 1 else 0,
        "min_ms": min(times) * 1000,
        "max_ms": max(times) * 1000,
        "trials": num_trials,
    }


def benchmark_full_iteration(dataset: MultimodalBiometricDataset, num_rounds: int = 5) -> dict:
    """Time iterating through all samples."""
    times = []
    for _ in range(num_rounds):
        start = time.perf_counter()
        for i in range(len(dataset)):
            _ = dataset[i]
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    return {
        "mean_ms": statistics.mean(times) * 1000,
        "median_ms": statistics.median(times) * 1000,
        "std_ms": statistics.stdev(times) * 1000 if len(times) > 1 else 0,
        "num_samples": len(dataset),
        "rounds": num_rounds,
    }


def benchmark_dataloader(dataset: MultimodalBiometricDataset, batch_size: int = 8, num_workers: int = 0) -> dict:
    """Time DataLoader throughput."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Warmup
    for batch in loader:
        break

    times = []
    for _ in range(3):
        start = time.perf_counter()
        num_batches = 0
        for batch in loader:
            num_batches += 1
        elapsed = time.perf_counter() - start
        times.append(elapsed)

    mean_time = statistics.mean(times)
    return {
        "mean_ms": mean_time * 1000,
        "batches_per_sec": len(loader) / mean_time if mean_time > 0 else 0,
        "samples_per_sec": len(dataset) / mean_time if mean_time > 0 else 0,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "num_batches": len(loader),
    }


def benchmark_memory(dataset: MultimodalBiometricDataset) -> dict:
    """Measure peak memory during full iteration."""
    gc.collect()
    tracemalloc.start()

    for i in range(len(dataset)):
        _ = dataset[i]

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "peak_mb": peak / (1024 * 1024),
        "current_mb": current / (1024 * 1024),
    }


def benchmark_dataset_init(
    raw_dir: str, num_people: int, fp_size: tuple, iris_size: tuple, cache_dir: str | None = None
) -> dict:
    """Time dataset initialization (discovery + loading metadata)."""
    times = []
    for _ in range(3):
        gc.collect()
        start = time.perf_counter()
        ds = MultimodalBiometricDataset(
            raw_dir=raw_dir, num_people=num_people,
            fp_size=fp_size, iris_size=iris_size,
            cache_dir=cache_dir,
        )
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        del ds

    return {
        "mean_ms": statistics.mean(times) * 1000,
        "median_ms": statistics.median(times) * 1000,
    }


def print_header(title: str) -> None:
    print(f"\n{'═' * 70}")
    print(f"  {title}")
    print(f"{'═' * 70}")


def print_comparison_table(results: list[dict]) -> None:
    """Print final comparison table."""
    print_header("SUMMARY — Raw BMP vs Parquet Cache")

    header = f"{'Metric':<35} {'Raw (BMP)':>12} {'Cached':>12} {'Speedup':>10}"
    print(header)
    print("─" * 70)

    for r in results:
        raw_val = r["raw"]
        cached_val = r["cached"]
        speedup = raw_val / cached_val if cached_val > 0 else float("inf")
        print(f"{r['metric']:<35} {raw_val:>10.1f}ms {cached_val:>10.1f}ms {speedup:>9.1f}×")


def main() -> None:
    cfg = load_config()
    raw_dir = cfg["data"]["raw_dir"]
    cache_dir = cfg["data"]["cache_dir"]
    num_people = cfg["data"]["num_people"]
    fp_size = tuple(cfg["preprocessing"]["fingerprint_size"])
    iris_size = tuple(cfg["preprocessing"]["iris_size"])
    batch_size = cfg["training"]["batch_size"]

    # Validate paths
    if not Path(raw_dir).exists():
        print(f"ERROR: Raw dataset not found at '{raw_dir}'")
        print("Download: kaggle datasets download -d ninadmehendale/multimodal-iris-fingerprint-biometric-data")
        sys.exit(1)

    has_cache = cache_exists(cache_dir)
    if not has_cache:
        print(f"WARNING: Parquet cache not found at '{cache_dir}'")
        print("Run 'python scripts/preprocess.py' first to generate cache.")
        print("Benchmarking raw loading only.\n")

    # ── Create datasets ──────────────────────────────────────────────────────

    print_header("BENCHMARK: Data Loading Performance")
    print(f"  Dataset:    {raw_dir}")
    print(f"  Cache:      {cache_dir} ({'found' if has_cache else 'NOT FOUND'})")
    print(f"  Persons:    {num_people}")
    print(f"  FP size:    {fp_size}")
    print(f"  Iris size:  {iris_size}")
    print(f"  Batch size: {batch_size}")

    ds_raw = MultimodalBiometricDataset(
        raw_dir=raw_dir, num_people=num_people,
        fp_size=fp_size, iris_size=iris_size,
        cache_dir=None,
    )
    print(f"\n  Raw dataset:    {len(ds_raw)} samples (use_cache={ds_raw.use_cache})")

    ds_cached = None
    if has_cache:
        ds_cached = MultimodalBiometricDataset(
            raw_dir=raw_dir, num_people=num_people,
            fp_size=fp_size, iris_size=iris_size,
            cache_dir=cache_dir,
        )
        print(f"  Cached dataset: {len(ds_cached)} samples (use_cache={ds_cached.use_cache})")

    comparison = []

    # ── 1. Dataset init time ─────────────────────────────────────────────────

    print_header("1. Dataset Initialization")
    raw_init = benchmark_dataset_init(raw_dir, num_people, fp_size, iris_size, cache_dir=None)
    print(f"  Raw:    {raw_init['mean_ms']:.1f}ms (scan dirs, find BMPs)")
    if has_cache:
        cached_init = benchmark_dataset_init(raw_dir, num_people, fp_size, iris_size, cache_dir=cache_dir)
        print(f"  Cached: {cached_init['mean_ms']:.1f}ms (read 3 parquet files)")
        comparison.append({"metric": "Dataset init", "raw": raw_init["mean_ms"], "cached": cached_init["mean_ms"]})

    # ── 2. Single sample latency ─────────────────────────────────────────────

    print_header("2. Single Sample Latency (__getitem__)")
    raw_single = benchmark_single_sample(ds_raw)
    print(f"  Raw:    mean={raw_single['mean_ms']:.2f}ms, median={raw_single['median_ms']:.2f}ms, "
          f"std={raw_single['std_ms']:.2f}ms (PIL open + resize + ToTensor)")
    if ds_cached:
        cached_single = benchmark_single_sample(ds_cached)
        print(f"  Cached: mean={cached_single['mean_ms']:.2f}ms, median={cached_single['median_ms']:.2f}ms, "
              f"std={cached_single['std_ms']:.2f}ms (bytes → numpy → tensor)")
        comparison.append({"metric": "Single sample (mean)", "raw": raw_single["mean_ms"], "cached": cached_single["mean_ms"]})

    # ── 3. Full dataset iteration ────────────────────────────────────────────

    print_header("3. Full Dataset Iteration")
    raw_full = benchmark_full_iteration(ds_raw)
    print(f"  Raw:    {raw_full['mean_ms']:.1f}ms for {raw_full['num_samples']} samples "
          f"({raw_full['mean_ms'] / raw_full['num_samples']:.2f}ms/sample)")
    if ds_cached:
        cached_full = benchmark_full_iteration(ds_cached)
        print(f"  Cached: {cached_full['mean_ms']:.1f}ms for {cached_full['num_samples']} samples "
              f"({cached_full['mean_ms'] / cached_full['num_samples']:.2f}ms/sample)")
        comparison.append({"metric": "Full iteration", "raw": raw_full["mean_ms"], "cached": cached_full["mean_ms"]})

    # ── 4. DataLoader throughput ─────────────────────────────────────────────

    print_header("4. DataLoader Throughput")
    for nw in [0, 2]:
        raw_dl = benchmark_dataloader(ds_raw, batch_size=batch_size, num_workers=nw)
        print(f"  Raw    (workers={nw}): {raw_dl['mean_ms']:.1f}ms total, "
              f"{raw_dl['samples_per_sec']:.1f} samples/sec, "
              f"{raw_dl['batches_per_sec']:.1f} batches/sec")
        if ds_cached:
            cached_dl = benchmark_dataloader(ds_cached, batch_size=batch_size, num_workers=nw)
            print(f"  Cached (workers={nw}): {cached_dl['mean_ms']:.1f}ms total, "
                  f"{cached_dl['samples_per_sec']:.1f} samples/sec, "
                  f"{cached_dl['batches_per_sec']:.1f} batches/sec")
            comparison.append({
                "metric": f"DataLoader (workers={nw})",
                "raw": raw_dl["mean_ms"],
                "cached": cached_dl["mean_ms"],
            })

    # ── 5. Memory usage ──────────────────────────────────────────────────────

    print_header("5. Peak Memory (full iteration)")
    raw_mem = benchmark_memory(ds_raw)
    print(f"  Raw:    peak={raw_mem['peak_mb']:.2f}MB")
    if ds_cached:
        cached_mem = benchmark_memory(ds_cached)
        print(f"  Cached: peak={cached_mem['peak_mb']:.2f}MB")

    # ── Summary table ────────────────────────────────────────────────────────

    if comparison:
        print_comparison_table(comparison)
    else:
        print("\n Run 'python scripts/preprocess.py' to generate cache for full comparison.")

    print()


if __name__ == "__main__":
    main()
