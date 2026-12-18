#!/usr/bin/env python3
"""Improved duplicate/leakage check, replacing the cosine-similarity-in-PCA-
space version (that metric is unreliable in an 8-dim, class-clustered space --
near-100% pairwise cosine similarity there is close to geometrically
guaranteed and not a real leakage signal; its near-duplicate numbers are not
reused here).

CIC-IDS2017: Option A, flow-identity check. The raw release files for THIS
dataset actually retain flow_id/source_ip/destination_ip/source_port/
destination_port/timestamp before cleaning (confirmed by inspecting load_raw()
output directly) -- so we check whether the same actual flow identity appears
in both train and test.

UNSW-NB15: Option A is NOT possible. Confirmed by inspecting load_raw()
output: the only identity-like column present in the actual release files
used here (UNSW_NB15_training-set.csv / testing-set.csv, the pre-split
release) is a row-index column 'id' -- srcip/dstip/sport/dsport/stime/ltime
(listed defensively in qsnn/data/datasets.py's drop_cols for the fuller UNSW-
NB15 release variant) are not present in this release's files at all, so no
flow-identity check is possible from this data. Falls back to Option B:
Euclidean nearest-neighbor distance in the pre-scaling, standardized,
one-hot-encoded raw feature space (not the PCA-reduced space).

The legitimate exact-duplicate-rate numbers from the earlier check (7.5-7.7%
UNSW, 0.13-0.46% CIC -- a feature-selection artifact, already explained) are
NOT recomputed here; only the near-duplicate/leakage signal is replaced.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from qsnn.config import Config
from qsnn.data.datasets import load_raw
from qsnn.data.preprocess import clean_frame, encode_features, extract_labels

OUT_DIR = "results/revision/duplicate_check_v2"


def split_with_index(X, y, idx, test_size, val_size, seed):
    strat = y if np.bincount(y).min() >= 2 else None
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, idx, test_size=test_size, random_state=seed, stratify=strat)
    strat2 = y_tr if np.bincount(y_tr).min() >= 2 else None
    val_frac = val_size / (1.0 - test_size)
    X_tr, X_va, y_tr, y_va, idx_tr, idx_va = train_test_split(
        X_tr, y_tr, idx_tr, test_size=val_frac, random_state=seed, stratify=strat2)
    return (X_tr, idx_tr), (X_va, idx_va), (X_te, idx_te)


def cicids2017_flow_identity_check() -> dict:
    cfg = Config.from_yaml("configs/cicids2017.yaml")
    d = cfg.data
    raw_df, spec = load_raw(d.dataset, d.root, d.max_rows, d.seed)
    identity_cols = ["flow_id", "source_ip", "destination_ip",
                     "source_port", "destination_port", "timestamp"]
    identity_cols = [c for c in identity_cols if c in raw_df.columns]
    raw_identity = raw_df[identity_cols].copy()

    df_clean = clean_frame(raw_df, spec)
    X_df, y, _ = extract_labels(df_clean, spec, d.binary, d.min_class_count)
    idx = X_df.index.to_numpy()
    X, _ = encode_features(X_df, spec)

    (X_tr, idx_tr), (X_va, idx_va), (X_te, idx_te) = split_with_index(
        X, y, idx, d.test_size, d.val_size, d.seed)

    train_ids_full = set(map(tuple, raw_identity.loc[idx_tr, identity_cols].to_numpy()))
    test_ids_full = raw_identity.loc[idx_te, identity_cols].to_numpy()

    five_tuple_cols = [c for c in identity_cols if c != "flow_id" and c != "timestamp"]
    train_ids_5tuple = set(map(tuple, raw_identity.loc[idx_tr, five_tuple_cols].to_numpy()))
    test_ids_5tuple = raw_identity.loc[idx_te, five_tuple_cols].to_numpy()

    n = len(idx_te)
    full_hits = sum(1 for row in map(tuple, test_ids_full) if row in train_ids_full)
    tuple_hits = sum(1 for row in map(tuple, test_ids_5tuple) if row in train_ids_5tuple)

    return {
        "method": "flow_identity_exact_match",
        "identity_columns_used_full": identity_cols,
        "identity_columns_used_5tuple_no_timestamp": five_tuple_cols,
        "n_train": len(idx_tr), "n_test": n,
        "full_identity_match_count": full_hits,
        "full_identity_match_pct": 100.0 * full_hits / n,
        "five_tuple_match_count_ignoring_timestamp": tuple_hits,
        "five_tuple_match_pct_ignoring_timestamp": 100.0 * tuple_hits / n,
    }


def unsw_euclidean_check() -> dict:
    cfg = Config.from_yaml("configs/unsw_nb15.yaml")
    d = cfg.data
    raw_df, spec = load_raw(d.dataset, d.root, d.max_rows, d.seed)

    identity_candidates = ["srcip", "dstip", "sport", "dsport", "stime", "ltime"]
    present = [c for c in identity_candidates if c in raw_df.columns]

    df_clean = clean_frame(raw_df, spec)
    X_df, y, _ = extract_labels(df_clean, spec, d.binary, d.min_class_count)
    idx = X_df.index.to_numpy()
    X, _ = encode_features(X_df, spec)  # pre-scaling, pre-MI, pre-PCA, one-hot encoded

    (X_tr, idx_tr), (X_va, idx_va), (X_te, idx_te) = split_with_index(
        X, y, idx, d.test_size, d.val_size, d.seed)

    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(X_tr_s)
    dist, _ = nn.kneighbors(X_te_s)
    d1 = dist[:, 0]

    n = len(X_te_s)
    return {
        "method": "euclidean_nn_distance_prescaling_raw_feature_space",
        "note": ("Option A (flow-identity) not possible: the only identity-like "
                 "column present in the actual release files used here is 'id' "
                 "(a row index); srcip/dstip/sport/dsport/stime/ltime are not "
                 "present in UNSW_NB15_training-set.csv / testing-set.csv."),
        "identity_columns_checked_but_absent": identity_candidates,
        "identity_columns_actually_present": present,
        "feature_space_dims": X_tr.shape[1],
        "n_train": len(idx_tr), "n_test": n,
        "nn_distance_percentiles": {
            "min": float(d1.min()), "p1": float(np.percentile(d1, 1)),
            "p5": float(np.percentile(d1, 5)), "p25": float(np.percentile(d1, 25)),
            "median": float(np.median(d1)), "p75": float(np.percentile(d1, 75)),
            "p95": float(np.percentile(d1, 95)), "max": float(d1.max()),
        },
        "near_zero_distance_count_lt_1e-6": int((d1 < 1e-6).sum()),
        "near_zero_distance_pct_lt_1e-6": 100.0 * float((d1 < 1e-6).sum()) / n,
        "near_duplicate_count_lt_0.1": int((d1 < 0.1).sum()),
        "near_duplicate_pct_lt_0.1": 100.0 * float((d1 < 0.1).sum()) / n,
        "near_duplicate_count_lt_0.5": int((d1 < 0.5).sum()),
        "near_duplicate_pct_lt_0.5": 100.0 * float((d1 < 0.5).sum()) / n,
    }


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {
        "cicids2017": cicids2017_flow_identity_check(),
        "unsw_nb15": unsw_euclidean_check(),
    }
    print(json.dumps(report, indent=2))
    with open(os.path.join(OUT_DIR, "duplicate_check_v2.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n[io] saved -> {OUT_DIR}/duplicate_check_v2.json")


if __name__ == "__main__":
    main()
