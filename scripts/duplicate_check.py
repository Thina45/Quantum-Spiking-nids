#!/usr/bin/env python3
"""Exact and near-duplicate flow check across train/val/test, both datasets,
seed 42 (the headline split).

Two passes, both against the ACTUAL arrays used by the model:
  (a) the final 8-dim PCA-reduced representation (data/processed/<dataset>.npz)
  (b) the richer pre-PCA, post-MI-filter representation (reconstructed by
      replicating qsnn/data/preprocess.py's steps up to the PCA call, same
      seed, same split), for a more sensitive near-duplicate signal than an
      8-dim projection can give.

Near-duplicate threshold: cosine similarity >= 0.999 (very high -- essentially
identical after scaling), reported alongside exact (byte-identical) matches.
Read-only / inference-equivalent: does not modify any existing file.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.neighbors import NearestNeighbors

from qsnn.config import Config
from qsnn.data.datasets import load_raw
from qsnn.data.preprocess import clean_frame, encode_features, extract_labels, make_scaler
from qsnn.data.preprocess import load_bundle
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

OUT_DIR = "results/revision/duplicate_check"
DATASETS = {
    "unsw_nb15": "configs/unsw_nb15.yaml",
    "cicids2017": "configs/cicids2017.yaml",
}


def check_arrays(X_train: np.ndarray, X_test: np.ndarray, label: str) -> dict:
    nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(X_train)
    dist, _ = nn.kneighbors(X_test)
    sim = 1.0 - dist[:, 0]

    # exact duplicates: a hash-set membership check (robust, no float tolerance surprises)
    train_set = {row.tobytes() for row in X_train}
    exact_hits = sum(1 for row in X_test if row.tobytes() in train_set)

    near_hits_999 = int((sim >= 0.999).sum())
    near_hits_995 = int((sim >= 0.995).sum())

    n = len(X_test)
    result = {
        "representation": label,
        "n_train": len(X_train), "n_test": n,
        "exact_duplicate_count": exact_hits,
        "exact_duplicate_pct": 100.0 * exact_hits / n,
        "near_duplicate_count_cos_ge_0.999": near_hits_999,
        "near_duplicate_pct_cos_ge_0.999": 100.0 * near_hits_999 / n,
        "near_duplicate_count_cos_ge_0.995": near_hits_995,
        "near_duplicate_pct_cos_ge_0.995": 100.0 * near_hits_995 / n,
        "mean_nearest_neighbor_cosine_similarity": float(sim.mean()),
    }
    return result


def reconstruct_pre_pca(dataset: str, config_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Replicates build_dataset()'s steps up to (not including) the PCA
    reduction, with the same seed/test_size/val_size/MI-filter settings, so
    the near-duplicate check also runs on the richer pre-reduction feature
    space. Mirrors qsnn/data/preprocess.py:build_dataset exactly for this
    portion; does not modify that function."""
    cfg = Config.from_yaml(config_path)
    d = cfg.data
    df, spec = load_raw(d.dataset, d.root, d.max_rows, d.seed)
    df = clean_frame(df, spec)
    X_df, y, _ = extract_labels(df, spec, d.binary, d.min_class_count)
    X, _ = encode_features(X_df, spec)

    strat = y if np.bincount(y).min() >= 2 else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=d.test_size, random_state=d.seed, stratify=strat)
    strat = y_tr if np.bincount(y_tr).min() >= 2 else None
    val_frac = d.val_size / (1.0 - d.test_size)
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_tr, y_tr, test_size=val_frac, random_state=d.seed, stratify=strat)

    scaler = make_scaler(d.scaler, d.seed).fit(X_tr)
    X_tr, X_te = scaler.transform(X_tr).astype(np.float32), scaler.transform(X_te).astype(np.float32)

    if d.select_k and 0 < d.select_k < X_tr.shape[1]:
        sub = min(len(X_tr), 20_000)
        rng = np.random.default_rng(d.seed)
        s = rng.choice(len(X_tr), size=sub, replace=False)
        mi = mutual_info_classif(X_tr[s], y_tr[s], random_state=d.seed)
        keep = np.sort(np.argsort(mi)[::-1][:d.select_k])
        X_tr, X_te = X_tr[:, keep], X_te[:, keep]

    return X_tr, X_te


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {}

    for dataset, config_path in DATASETS.items():
        print(f"=== {dataset} ===")
        res = {}

        # (a) final 8-dim PCA-reduced bundle -- the arrays the model actually sees
        bundle = load_bundle(f"data/processed/{dataset}.npz")
        r_final = check_arrays(bundle.X_train, bundle.X_test, "final_8dim_post_pca")
        res["final_8dim_post_pca"] = r_final
        print(f"  [final 8-dim]  exact={r_final['exact_duplicate_count']} "
              f"({r_final['exact_duplicate_pct']:.3f}%)  "
              f"near(>=0.999)={r_final['near_duplicate_count_cos_ge_0.999']} "
              f"({r_final['near_duplicate_pct_cos_ge_0.999']:.3f}%)  "
              f"near(>=0.995)={r_final['near_duplicate_count_cos_ge_0.995']} "
              f"({r_final['near_duplicate_pct_cos_ge_0.995']:.3f}%)")

        # (b) pre-PCA, post-MI-filter feature space -- more sensitive check
        X_tr_pre, X_te_pre = reconstruct_pre_pca(dataset, config_path)
        r_pre = check_arrays(X_tr_pre, X_te_pre, "pre_pca_post_mi_filter")
        res["pre_pca_post_mi_filter"] = r_pre
        print(f"  [pre-PCA {X_tr_pre.shape[1]}-dim]  exact={r_pre['exact_duplicate_count']} "
              f"({r_pre['exact_duplicate_pct']:.3f}%)  "
              f"near(>=0.999)={r_pre['near_duplicate_count_cos_ge_0.999']} "
              f"({r_pre['near_duplicate_pct_cos_ge_0.999']:.3f}%)  "
              f"near(>=0.995)={r_pre['near_duplicate_count_cos_ge_0.995']} "
              f"({r_pre['near_duplicate_pct_cos_ge_0.995']:.3f}%)")

        report[dataset] = res

    out_path = os.path.join(OUT_DIR, "duplicate_check.json")
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n[io] saved -> {out_path}")


if __name__ == "__main__":
    main()
