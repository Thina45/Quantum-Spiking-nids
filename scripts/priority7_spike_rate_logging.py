#!/usr/bin/env python3
"""Priority 7 (R3#4, second half): per-layer spike-rate logging under noise.

"Measuring layer-wise spike rates on the same flows would also allow the
authors to test their explanation that noise suppresses firing."

No retraining: reuses the exact checkpoints/noisesub bundles already used by
threshold_recalibration.py and priority3_noise_decoupled.py. For every
(dataset, seed, p) combo already in threshold_recalibration.csv (p in
[0.05, 0.1], 3 seeds, 2 datasets), runs a forward pass over that seed's test
set at that noise level and logs the batch-size-weighted mean spike rate
PER QLIF LAYER (qsnn/models/qsnn.py already tracks this per-forward-call in
model._spike_rates, a list indexed by layer -- no model change needed). Also
runs the same test set at p=0 (noise-free) per seed as the clean baseline.

    python -u scripts/priority7_spike_rate_logging.py
"""
from __future__ import annotations

import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

torch.set_num_threads(6)

from qsnn.config import Config
from qsnn.data.preprocess import load_bundle
from qsnn.engine import resolve_device, set_seed
from qsnn.models.qsnn import build_model
from qsnn.utils import banner

OUT_DIR = "results/revision/spike_rate_logging"
OUT_CSV = os.path.join(OUT_DIR, "spike_rate_logging.csv")

DAMPING_RATIO = 0.5
DATASETS = {"unsw_nb15": "configs/unsw_nb15.yaml", "cicids2017": "configs/cicids2017.yaml"}
SEEDS = [42, 7, 13]
LEVELS = [0.0, 0.05, 0.1]

CHECKPOINTS = {
    ("unsw_nb15", 42): "artifacts/qsnn_unsw_v2/final.pt",
    ("unsw_nb15", 7): "artifacts/qsnn_unsw_seed7/final.pt",
    ("unsw_nb15", 13): "artifacts/qsnn_unsw_seed13/final.pt",
    ("cicids2017", 42): "artifacts/qsnn_cicids2017_v1/final.pt",
    ("cicids2017", 7): "artifacts/qsnn_cicids2017_seed7/final.pt",
    ("cicids2017", 13): "artifacts/qsnn_cicids2017_seed13/final.pt",
}
BUNDLES = {
    ("unsw_nb15", 42): "data/processed/unsw_nb15_noisesub.npz",
    ("unsw_nb15", 7): "data/processed/unsw_nb15_seed7_noisesub.npz",
    ("unsw_nb15", 13): "data/processed/unsw_nb15_seed13_noisesub.npz",
    ("cicids2017", 42): "data/processed/cicids2017_noisesub.npz",
    ("cicids2017", 7): "data/processed/cicids2017_seed7_noisesub.npz",
    ("cicids2017", 13): "data/processed/cicids2017_seed13_noisesub.npz",
}

FIELDS = ["dataset", "seed", "p", "amplitude_damping", "layer",
          "mean_spike_rate", "n_test", "eval_seconds"]


def already_done(out_csv: str, dataset: str, seed: int, p: float, layer: int) -> bool:
    if not os.path.exists(out_csv):
        return False
    with open(out_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if (row["dataset"] == dataset and int(row["seed"]) == seed
                    and abs(float(row["p"]) - p) < 1e-9 and int(row["layer"]) == layer):
                return True
    return False


def append_row(row: dict, out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    write_header = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)


def layerwise_spike_rates(model, X, device, n_layers, batch_size=256):
    """Batch-size-weighted mean spike rate per QLIF layer over the whole set."""
    n = X.shape[0]
    sums = np.zeros(n_layers)
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            model(xb)
            for layer, rate in enumerate(model._spike_rates):
                sums[layer] += rate * len(xb)
    return sums / n


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(banner("PRIORITY 7: PER-LAYER SPIKE-RATE LOGGING UNDER NOISE"), flush=True)

    for dataset, config_path in DATASETS.items():
        for seed in SEEDS:
            bundle = None
            state = None
            for p in LEVELS:
                g = p * DAMPING_RATIO
                combo_needed = any(
                    not already_done(OUT_CSV, dataset, seed, p, layer)
                    for layer in range(2)
                )
                if not combo_needed:
                    print(f"[skip] {dataset} seed={seed} p={p}", flush=True)
                    continue

                if bundle is None:
                    bundle = load_bundle(BUNDLES[(dataset, seed)])
                    ckpt = torch.load(CHECKPOINTS[(dataset, seed)], map_location="cpu",
                                      weights_only=False)
                    state = ckpt.get("state_dict", ckpt)

                cfg = Config.from_yaml(config_path).override({"train.seed": seed})
                set_seed(seed)
                cfg.model.n_classes = bundle.n_classes
                cfg.noise.enabled = p > 0
                cfg.noise.backend = "analytic"
                cfg.noise.depolarizing = p
                cfg.noise.amplitude_damping = g
                cfg.noise.shots = None

                device = resolve_device(cfg.train.device)
                model = build_model(cfg, bundle.n_features)
                model.load_state_dict(state, strict=True)
                model.to(device)
                n_layers = cfg.model.n_qlif_layers

                t0 = time.time()
                rates = layerwise_spike_rates(model, bundle.X_test, device, n_layers)
                elapsed = time.time() - t0

                for layer, rate in enumerate(rates):
                    row = {
                        "dataset": dataset, "seed": seed, "p": p,
                        "amplitude_damping": g, "layer": layer,
                        "mean_spike_rate": float(rate),
                        "n_test": int(len(bundle.y_test)),
                        "eval_seconds": round(elapsed, 1),
                    }
                    append_row(row, OUT_CSV)

                print(f"[done] {dataset} seed={seed} p={p:<5} "
                      f"spike_rates={[round(r, 4) for r in rates]} "
                      f"({elapsed/60:.1f} min) -> {OUT_CSV}", flush=True)

    print(banner("PRIORITY 7 COMPLETE"), flush=True)


if __name__ == "__main__":
    main()
