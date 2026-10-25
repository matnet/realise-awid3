#!/usr/bin/env python3
"""
REALISE v2 — T10: Raspberry Pi 4 On-Device Benchmark
====================================================
Run on the Pi 4: copy model .joblib files + this script, then run.

Requirements on Pi:
  pip install scikit-learn==1.5.* pandas numpy joblib

Usage:
  python bench_pi.py --models /path/to/models/ --data /path/to/test_sample.parquet
"""
import argparse, json, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

BATCH_SIZE = 100_000
N_SINGLE = 10_000

def load_models(model_dir):
    models = {}
    for name in ['full', 'realise_k10', 'rfe_k10', 'shap_k10']:
        path = Path(model_dir) / f'model_{name}.joblib'
        if path.exists():
            models[name] = joblib.load(path)
            print(f"  Loaded {name}: {path}")
        else:
            print(f"  WARNING: {name} not found at {path}")
    return models


def benchmark_model(model, X, name):
    n_samples = len(X)
    print(f"\n  --- {name} ({n_samples} samples) ---")

    # Amortised batch latency
    t0 = time.perf_counter()
    model.predict(X[:BATCH_SIZE])
    t1 = time.perf_counter()
    batch_n = min(BATCH_SIZE, n_samples)
    amortised_us = ((t1 - t0) / batch_n) * 1e6

    # Single-frame latency
    single_times = []
    n_single = min(N_SINGLE, n_samples)
    for i in range(n_single):
        ts = time.perf_counter()
        model.predict(X[i:i+1])
        single_times.append(time.perf_counter() - ts)

    single_ms_mean = np.mean(single_times) * 1000
    single_ms_p95 = np.percentile(single_times, 95) * 1000

    # Model size
    import io, pickle
    buf = io.BytesIO()
    pickle.dump(model, buf)
    size_mb = buf.tell() / (1024 * 1024)

    results = {
        'model': name,
        'n_features': X.shape[1],
        'n_samples': n_samples,
        'amortised_latency_us': round(amortised_us, 4),
        'single_latency_ms_mean': round(single_ms_mean, 4),
        'single_latency_ms_p95': round(single_ms_p95, 4),
        'model_size_mb': round(size_mb, 4),
    }

    print(f"    Amortised: {amortised_us:.4f} µs/frame")
    print(f"    Single: mean={single_ms_mean:.4f}ms, P95={single_ms_p95:.4f}ms")
    print(f"    Model size: {size_mb:.4f} MB")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', required=True, help='Directory with model .joblib files')
    parser.add_argument('--data', required=True, help='Test data .parquet file')
    parser.add_argument('--output', default='pi_bench_results.json')
    args = parser.parse_args()

    print("=" * 50)
    print("REALISE v2 — Raspberry Pi 4 Benchmark")
    print("=" * 50)

    # System info
    import platform
    print(f"\nSystem: {platform.platform()}")
    print(f"Python: {sys.version}")

    # Load data
    print(f"\nLoading test data: {args.data}")
    test = pd.read_parquet(args.data)
    if 'label' in test.columns:
        X = test.drop(columns=['label']).values
    else:
        X = test.values
    print(f"  Shape: {X.shape}")

    # Load models
    models = load_models(args.models)
    if not models:
        print("ERROR: No models found!")
        sys.exit(1)

    # Benchmark
    all_results = {}
    for name, model in models.items():
        all_results[name] = benchmark_model(model, X, name)

    # Save
    output_path = Path(args.output)
    with open(output_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()
