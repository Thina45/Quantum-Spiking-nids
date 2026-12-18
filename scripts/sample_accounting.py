#!/usr/bin/env python3
"""Full sample-size accounting: raw sampled records -> final train/val/test,
with class distribution (benign/attack) at every stage, both datasets,
seed 42 (the headline split). Read-only: replicates build_dataset()'s steps,
does not modify any existing file or pipeline function.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.model_selection import train_test_split

from qsnn.config import Config
from qsnn.data.datasets import load_raw
from qsnn.data.preprocess import clean_frame, encode_features, extract_labels, undersample

OUT_DIR = "results/revision/sample_accounting"
DATASETS = {
    "unsw_nb15": "configs/unsw_nb15.yaml",
    "cicids2017": "configs/cicids2017.yaml",
}


def class_dist(y: np.ndarray) -> dict:
    vals, counts = np.unique(y, return_counts=True)
    d = {"benign": 0, "attack": 0}
    for v, c in zip(vals, counts):
        d["benign" if v == 0 else "attack"] = int(c)
    d["total"] = int(len(y))
    return d


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    report = {}

    for dataset, config_path in DATASETS.items():
        print(f"=== {dataset} ===")
        cfg = Config.from_yaml(config_path)
        d = cfg.data
        stages = []

        df, spec = load_raw(d.dataset, d.root, d.max_rows, d.seed)
        stages.append(("raw_sampled", len(df), None))

        df_clean = clean_frame(df, spec)
        stages.append(("after_cleaning_dedup", len(df_clean), None))

        X_df, y, class_names = extract_labels(df_clean, spec, d.binary, d.min_class_count)
        stages.append(("after_label_extraction", len(y), class_dist(y)))

        X, _ = encode_features(X_df, spec)

        strat = y if np.bincount(y).min() >= 2 else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=d.test_size, random_state=d.seed, stratify=strat)
        strat2 = y_tr if np.bincount(y_tr).min() >= 2 else None
        val_frac = d.val_size / (1.0 - d.test_size)
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_tr, y_tr, test_size=val_frac, random_state=d.seed, stratify=strat2)

        stages.append(("after_split_train_pre_undersample", len(y_tr), class_dist(y_tr)))
        stages.append(("after_split_val", len(y_va), class_dist(y_va)))
        stages.append(("after_split_test", len(y_te), class_dist(y_te)))

        if d.balance == "undersample":
            X_tr_bal, y_tr_bal = undersample(X_tr, y_tr, d.seed)
            stages.append(("after_undersample_train_final", len(y_tr_bal), class_dist(y_tr_bal)))
        else:
            stages.append(("after_undersample_train_final", len(y_tr), class_dist(y_tr)))

        print(f"  {'stage':<38}{'n':>10}  class_dist")
        for name, n, dist in stages:
            print(f"  {name:<38}{n:>10}  {dist}")

        report[dataset] = [{"stage": s, "n": n, "class_distribution": c} for s, n, c in stages]

    out_path = os.path.join(OUT_DIR, "sample_accounting.json")
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n[io] saved -> {out_path}")


if __name__ == "__main__":
    main()
