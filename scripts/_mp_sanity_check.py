#!/usr/bin/env python3
"""Sanity-check: does multiprocessing actually speed up the noisy-inference
bottleneck, and with how many threads/worker? Measures real numbers on a
100-row slice before any commitment to the full run. Does not write any
production output; purely diagnostic."""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from qsnn.config import Config
from qsnn.data.preprocess import load_bundle
from qsnn.engine import resolve_device
from qsnn.models.qsnn import build_model
from scripts._mp_worker import run_chunk

N_ROWS = 100
DAMPING_RATIO = 0.5
P = 0.05
CONFIG_PATH = "configs/unsw_nb15.yaml"
CHECKPOINT = "artifacts/qsnn_unsw_v2/final.pt"
BUNDLE = "data/processed/unsw_nb15_noisesub.npz"


def serial_baseline(X, cfg, state):
    model = build_model(cfg, X.shape[1])
    model.load_state_dict(state, strict=True)
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        xb = torch.as_tensor(X, dtype=torch.float32)
        _ = model(xb)
    return time.perf_counter() - t0


def parallel_run(X, config_path, state, n_classes, n_features, n_workers, num_threads):
    chunks = np.array_split(X, n_workers)
    args = [
        (chunk, config_path, state, n_classes, n_features, P, DAMPING_RATIO, num_threads, i)
        for i, chunk in enumerate(chunks)
    ]
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    with ctx.Pool(processes=n_workers) as pool:
        results = pool.map(run_chunk, args)
    secs = time.perf_counter() - t0
    results.sort(key=lambda r: r[0])
    probs = np.concatenate([r[1] for r in results], axis=0)
    return secs, probs


def main() -> None:
    bundle = load_bundle(BUNDLE)
    X = bundle.X_test[:N_ROWS]
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    cfg = Config.from_yaml(CONFIG_PATH)
    cfg.model.n_classes = bundle.n_classes
    cfg.noise.enabled = True
    cfg.noise.backend = "analytic"
    cfg.noise.depolarizing = P
    cfg.noise.amplitude_damping = P * DAMPING_RATIO
    cfg.noise.shots = None

    print(f"=== serial baseline, n={N_ROWS} ===")
    serial_secs = serial_baseline(X, cfg, state)
    serial_rate = N_ROWS / serial_secs
    print(f"serial: {serial_secs:.1f}s total, {serial_secs/N_ROWS*1000:.1f} ms/sample, "
          f"{serial_rate:.3f} samples/sec")

    for n_workers in (8,):
        for num_threads in (1,):
            print(f"\n=== parallel: n_workers={n_workers}  torch_threads_per_worker={num_threads} ===")
            secs, probs = parallel_run(X, CONFIG_PATH, state, bundle.n_classes,
                                        bundle.n_features, n_workers, num_threads)
            rate = N_ROWS / secs
            speedup = serial_secs / secs
            print(f"parallel: {secs:.1f}s total, {secs/N_ROWS*1000:.1f} ms/sample, "
                  f"{rate:.3f} samples/sec, SPEEDUP={speedup:.2f}x")


if __name__ == "__main__":
    main()
