#!/usr/bin/env python3
"""Priority 3 (R3): decoupled noise-channel sweep.

The paper's main noise sweep (scripts/eval_noise.py) couples the two
channels via amplitude_damping = 0.5 * depolarizing, so p alone describes
the whole curve. This script sweeps depolarizing probability p and
amplitude-damping gamma INDEPENDENTLY over a grid, on an already-trained
checkpoint (no retraining -- same model.eval() forward pass as
eval_noise.py, just noise.depolarizing and noise.amplitude_damping set
separately instead of one from the other).

Scope (time-boxed against the Dec 22 deadline): seed 42 only (the seed the
paper's headline noise_sweep.json already uses), both datasets, on the
existing 2000-row stratified test subsample used throughout the revision
(data/processed/<dataset>_noisesub.npz). Extending to seeds 7/13 is a
simple re-run with SEEDS extended below -- not done here without checking
back first, since each grid point costs ~45-60 min on this machine's
default.mixed simulator.

    python -u scripts/priority3_noise_decoupled.py
"""
from __future__ import annotations

import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

torch.set_num_threads(4)

from qsnn.config import Config
from qsnn.data.preprocess import load_bundle
from qsnn.engine import evaluate, make_loaders, resolve_device, set_seed
from qsnn.models.qsnn import build_model
from qsnn.utils import banner

OUT_DIR = "results/revision/noise_decoupled"
OUT_CSV = os.path.join(OUT_DIR, "noise_decoupled.csv")

SEEDS = [42]
DATASETS = {
    "unsw_nb15": ("configs/unsw_nb15.yaml", "artifacts/qsnn_unsw_v2/final.pt",
                  "data/processed/unsw_nb15_noisesub.npz"),
    "cicids2017": ("configs/cicids2017.yaml", "artifacts/qsnn_cicids2017_v1/final.pt",
                   "data/processed/cicids2017_noisesub.npz"),
}
DEPOLARIZING_LEVELS = [0.0, 0.02, 0.05, 0.1]
DAMPING_LEVELS = [0.0, 0.02, 0.05, 0.1]

FIELDS = ["dataset", "seed", "depolarizing", "amplitude_damping",
          "accuracy", "f1", "recall", "fpr", "roc_auc", "n_test", "eval_seconds"]


def already_done(out_csv: str, dataset: str, seed: int, p: float, g: float) -> bool:
    if not os.path.exists(out_csv):
        return False
    with open(out_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if (row["dataset"] == dataset and int(row["seed"]) == seed
                    and abs(float(row["depolarizing"]) - p) < 1e-9
                    and abs(float(row["amplitude_damping"]) - g) < 1e-9):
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


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(banner("PRIORITY 3: DECOUPLED NOISE-CHANNEL SWEEP"), flush=True)

    for dataset, (config_path, ckpt_path, bundle_path) in DATASETS.items():
        for seed in SEEDS:
            bundle = None
            state = None
            for p in DEPOLARIZING_LEVELS:
                for g in DAMPING_LEVELS:
                    if already_done(OUT_CSV, dataset, seed, p, g):
                        print(f"[skip] {dataset} seed={seed} p={p} gamma={g}", flush=True)
                        continue

                    if bundle is None:
                        bundle = load_bundle(bundle_path)
                        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                        state = ckpt.get("state_dict", ckpt)

                    cfg = Config.from_yaml(config_path).override({"train.seed": seed})
                    set_seed(seed)
                    cfg.model.n_classes = bundle.n_classes
                    cfg.noise.enabled = (p > 0 or g > 0)
                    cfg.noise.backend = "analytic"
                    cfg.noise.depolarizing = p
                    cfg.noise.amplitude_damping = g
                    cfg.noise.shots = None

                    device = resolve_device(cfg.train.device)
                    model = build_model(cfg, bundle.n_features)
                    model.load_state_dict(state, strict=True)
                    model.to(device)
                    loaders = make_loaders(bundle, cfg)

                    t0 = time.time()
                    m, *_ = evaluate(model, loaders["test"], device, bundle.n_classes)
                    elapsed = time.time() - t0

                    row = {
                        "dataset": dataset, "seed": seed,
                        "depolarizing": p, "amplitude_damping": g,
                        "accuracy": m.get("accuracy"), "f1": m.get("f1"),
                        "recall": m.get("recall"), "fpr": m.get("fpr"),
                        "roc_auc": m.get("roc_auc"),
                        "n_test": int(len(bundle.y_test)),
                        "eval_seconds": round(elapsed, 1),
                    }
                    append_row(row, OUT_CSV)
                    print(f"[done] {dataset} seed={seed} p={p:<5} gamma={g:<5} "
                          f"f1={m.get('f1'):.4f} fpr={m.get('fpr'):.4f} "
                          f"({elapsed/60:.1f} min) -> {OUT_CSV}", flush=True)

    print(banner("PRIORITY 3 COMPLETE"), flush=True)


if __name__ == "__main__":
    main()
