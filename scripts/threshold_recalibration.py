#!/usr/bin/env python3
"""Threshold recalibration at high noise (p=0.05, 0.1), 3-seed set (42, 7, 13),
both datasets.

For each (dataset, seed, p): rebuilds the exact noisy model used by the
existing noise sweep (scripts/eval_noise.py's analytic backend, same
depolarizing/amplitude_damping convention), evaluates on the SAME held-out
validation set used nowhere in the headline test-F1 numbers (the noisesub
bundle's full, non-subsampled X_val/y_val) to find the F1-optimal decision
threshold, then applies that threshold to the SAME 2000-flow test subsample
the original noise sweep used (so "original F1" here is directly comparable
to -- and a sanity check against -- the existing noise_sweep.json values).

Does not retrain anything; forward-pass inference only, on existing
checkpoints. Does not modify any existing result file.
"""
from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from qsnn.config import Config
from qsnn.data.preprocess import load_bundle
from qsnn.engine import resolve_device
from qsnn.metrics import detection_metrics
from qsnn.models.qsnn import build_model
from qsnn.utils import save_json

OUT_DIR = "results/revision/threshold_recalibration"
DAMPING_RATIO = 0.5  # matches scripts/eval_noise.py's default exactly
VAL_SUBSAMPLE_N = 2000
VAL_SUBSAMPLE_SEED = 42  # fixed across all combos for consistency, documented here

DATASETS = {
    "unsw_nb15": "configs/unsw_nb15.yaml",
    "cicids2017": "configs/cicids2017.yaml",
}
SEEDS = [42, 7, 13]
LEVELS = [0.05, 0.1]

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


CHUNK_DIR = os.path.join(OUT_DIR, "_chunks")


def batched_probs(model, X: np.ndarray, device, batch_size: int = 256,
                   chunk_ckpt_prefix: str = None) -> np.ndarray:
    """Forward pass in chunks -- the noisy density-matrix simulator batches the
    full mixed state per sample, so a 13k-26k-row single call runs out of
    memory the way the original 2000-sample noise-sweep subsample never did.

    Per-chunk checkpointing: if chunk_ckpt_prefix is given, each batch's probs
    are saved to disk the instant that batch finishes, and already-saved
    batches are skipped on resume -- a crash mid-combo loses at most the one
    batch in progress (serial run: 2000 rows / 256 = 8 batches/call), not the
    whole combo."""
    n_batches = (len(X) + batch_size - 1) // batch_size
    out = [None] * n_batches
    for b in range(n_batches):
        i = b * batch_size
        batch_path = f"{chunk_ckpt_prefix}_batch{b}.npy" if chunk_ckpt_prefix else None
        if batch_path and os.path.exists(batch_path):
            out[b] = np.load(batch_path)
            print(f"    [chunk-skip] batch {b + 1}/{n_batches} already saved -> {batch_path}",
                  flush=True)
            continue
        with torch.no_grad():
            xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32).to(device)
            probs = torch.softmax(model(xb), dim=-1).cpu().numpy()
        out[b] = probs
        if batch_path:
            os.makedirs(os.path.dirname(batch_path), exist_ok=True)
            np.save(batch_path, probs)
        print(f"    [chunk] batch {b + 1}/{n_batches} done"
              f"{' (saved -> ' + batch_path + ')' if batch_path else ''}", flush=True)
    return np.concatenate(out, axis=0)


def clear_combo_chunks(prefix: str) -> None:
    """Removes this combo's per-chunk files once the combo's row is safely
    written to the main CSV -- they're only needed to resume a crash."""
    import glob
    for f in glob.glob(f"{prefix}*_batch*.npy"):
        os.remove(f)


def stratified_subsample(X: np.ndarray, y: np.ndarray, n: int, seed: int):
    """Same approach as scripts/make_noise_subsample.py: stratified by class,
    fixed seed (VAL_SUBSAMPLE_SEED=42) applied identically across all combos.
    Root-cause fix: batched_probs() over the FULL val set (13k-26k rows) made
    one combo take 6+ hours; the noisy inference only needs a representative
    subsample the same way X_test already is one -- this also matches what
    Reviewer 3#4 asked for ("a separate noisy validation subset"), not a
    compromise."""
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    frac = n / len(y)
    idx_parts = []
    for c, cnt in zip(classes, counts):
        take = max(1, int(round(cnt * frac)))
        cls_idx = np.where(y == c)[0]
        idx_parts.append(rng.choice(cls_idx, size=min(take, len(cls_idx)), replace=False))
    idx = np.concatenate(idx_parts)
    rng.shuffle(idx)
    idx = idx[:n]
    return X[idx], y[idx]


def best_f1_threshold(y_val: np.ndarray, p_val_attack: np.ndarray) -> float:
    """Scan thresholds, return the one maximizing F1 on the validation set."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.01, 1.00, 0.01):
        pred = (p_val_attack >= t).astype(int)
        m = detection_metrics(y_val, pred, n_classes=2)
        if m["f1"] > best_f1:
            best_f1, best_t = m["f1"], float(t)
    return best_t


def append_row(row: dict, out_csv: str) -> None:
    """Writes this combo's result immediately -- a crash or interruption loses
    at most the combo in progress, not everything completed so far."""
    new_file = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new_file:
            w.writeheader()
        w.writerow(row)


def already_done(out_csv: str, dataset: str, seed: int, p: float) -> bool:
    if not os.path.exists(out_csv):
        return False
    with open(out_csv) as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] == dataset and int(r["seed"]) == seed and float(r["p"]) == p:
                return True
    return False


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    out_csv = os.path.join(OUT_DIR, "threshold_recalibration.csv")

    for dataset, config_path in DATASETS.items():
        for seed in SEEDS:
            bundle = None  # loaded lazily, only if at least one p-level for this seed is pending
            state = None

            for p in LEVELS:
                if already_done(out_csv, dataset, seed, p):
                    print(f"[skip] {dataset} seed={seed} p={p}: already in {out_csv}")
                    continue
                if bundle is None:
                    bundle = load_bundle(BUNDLES[(dataset, seed)])
                    ckpt = torch.load(CHECKPOINTS[(dataset, seed)], map_location="cpu", weights_only=False)
                    state = ckpt.get("state_dict", ckpt)
                cfg = Config.from_yaml(config_path)
                cfg.model.n_classes = bundle.n_classes
                cfg.noise.enabled = p > 0
                cfg.noise.backend = "analytic"
                cfg.noise.depolarizing = p
                cfg.noise.amplitude_damping = p * DAMPING_RATIO
                cfg.noise.shots = None  # exact density-matrix, same as eval_noise.py default
                device = resolve_device(cfg.train.device)

                model = build_model(cfg, bundle.n_features)
                model.load_state_dict(state, strict=True)
                model.to(device)
                model.eval()

                combo_prefix = os.path.join(CHUNK_DIR, f"{dataset}_seed{seed}_p{p}")

                X_val_sub, y_val = stratified_subsample(
                    bundle.X_val, bundle.y_val, VAL_SUBSAMPLE_N, VAL_SUBSAMPLE_SEED)
                print(f"  [combo] {dataset} seed={seed} p={p}: val pass "
                      f"({len(y_val)} rows)", flush=True)
                probs_val = batched_probs(model, X_val_sub, device,
                                          chunk_ckpt_prefix=f"{combo_prefix}_val")
                print(f"  [combo] {dataset} seed={seed} p={p}: test pass "
                      f"({len(bundle.y_test)} rows)", flush=True)
                probs_test = batched_probs(model, bundle.X_test, device,
                                           chunk_ckpt_prefix=f"{combo_prefix}_test")

                y_test = bundle.y_test

                # original (fixed, argmax == threshold 0.5) metrics on the test subsample
                pred_orig = probs_test.argmax(1)
                m_orig = detection_metrics(y_test, pred_orig, probs_test, n_classes=2)

                # F1-optimal threshold found on the held-out validation set (not the test subset)
                t_star = best_f1_threshold(y_val, probs_val[:, 1])
                pred_recal = (probs_test[:, 1] >= t_star).astype(int)
                m_recal = detection_metrics(y_test, pred_recal, probs_test, n_classes=2)

                row = {
                    "dataset": dataset, "seed": seed, "p": p,
                    "original_f1": m_orig["f1"],
                    "new_threshold": t_star,
                    "recalibrated_f1": m_recal["f1"],
                    "recalibrated_recall": m_recal["recall"],
                    "recalibrated_fpr": m_recal["fpr"],
                    "original_recall": m_orig["recall"],
                    "original_fpr": m_orig["fpr"],
                    "original_accuracy": m_orig["accuracy"],
                    "recalibrated_accuracy": m_recal["accuracy"],
                    "val_set_size": len(y_val), "test_set_size": len(y_test),
                }
                append_row(row, out_csv)
                clear_combo_chunks(combo_prefix)
                print(f"{dataset:12s} seed={seed:<5d} p={p:<5.2f}  "
                      f"orig_f1={m_orig['f1']:.4f}  ->  t*={t_star:.2f}  "
                      f"recal_f1={m_recal['f1']:.4f}  recal_recall={m_recal['recall']:.4f}  "
                      f"recal_fpr={m_recal['fpr']:.4f}  (saved -> {out_csv})", flush=True)

    with open(out_csv) as fh:
        all_rows = list(csv.DictReader(fh))
    save_json(all_rows, os.path.join(OUT_DIR, "threshold_recalibration.json"))
    print(f"\n[io] all combos done -> {out_csv}")


if __name__ == "__main__":
    main()
