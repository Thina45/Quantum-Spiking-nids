#!/usr/bin/env python3
"""Diagnose the 822 CIC-IDS2017 exact flow-identity matches between train and
test (seed 42): why didn't clean_frame()'s drop_duplicates() catch these
before the split?

clean_frame() drops identity columns (flow_id, source_ip, destination_ip,
source_port, timestamp are all in the CIC-IDS2017 DatasetSpec's drop_cols)
BEFORE calling drop_duplicates() -- so dedup operates on the remaining
FEATURE columns only, never on identity. If two rows share identity but
their feature columns differ even slightly, drop_duplicates() correctly
treats them as distinct and keeps both -- they can then land in different
splits. This script checks, for a sample of the 822 matched rows, whether
the train/test copies' feature values are in fact identical or different.
"""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from qsnn.config import Config
from qsnn.data.datasets import load_raw
from qsnn.data.preprocess import clean_frame, encode_features, extract_labels


def main() -> None:
    cfg = Config.from_yaml("configs/cicids2017.yaml")
    d = cfg.data
    raw_df, spec = load_raw(d.dataset, d.root, d.max_rows, d.seed)
    identity_cols = ["flow_id", "source_ip", "destination_ip", "source_port",
                     "destination_port", "timestamp"]
    raw_identity = raw_df[identity_cols].copy()

    df_clean = clean_frame(raw_df, spec)
    print(f"after clean_frame (post dedup on FEATURE cols only): {len(df_clean)} rows "
          f"(raw had {len(raw_df)})")

    X_df, y, _ = extract_labels(df_clean, spec, d.binary, d.min_class_count)
    idx = X_df.index.to_numpy()
    X, feat_names = encode_features(X_df, spec)

    strat = y if np.bincount(y).min() >= 2 else None
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, idx, test_size=d.test_size, random_state=d.seed, stratify=strat)
    strat2 = y_tr if np.bincount(y_tr).min() >= 2 else None
    val_frac = d.val_size / (1.0 - d.test_size)
    X_tr, X_va, y_tr, y_va, idx_tr, idx_va = train_test_split(
        X_tr, y_tr, idx_tr, test_size=val_frac, random_state=d.seed, stratify=strat2)

    train_identity_to_rows = {}
    for pos, i in enumerate(idx_tr):
        key = tuple(raw_identity.loc[i, identity_cols])
        train_identity_to_rows.setdefault(key, []).append((i, pos))

    leaked = []
    for pos, i in enumerate(idx_te):
        key = tuple(raw_identity.loc[i, identity_cols])
        if key in train_identity_to_rows:
            leaked.append((i, pos, key))

    print(f"\nfound {len(leaked)} leaked (identity-matched) test rows (expect 822)")

    # inspect a sample: are the feature vectors identical or different?
    n_identical, n_different = 0, 0
    sample_diffs = []
    for i_test, pos_test, key in leaked:
        i_train, pos_train = train_identity_to_rows[key][0]
        row_test = X_te[pos_test]
        row_train = X_tr[pos_train]
        if np.array_equal(row_test, row_train):
            n_identical += 1
        else:
            n_different += 1
            if len(sample_diffs) < 5:
                diff_mask = row_test != row_train
                diffs = [(feat_names[j], float(row_train[j]), float(row_test[j]))
                         for j in np.where(diff_mask)[0][:5]]
                sample_diffs.append({
                    "flow_identity": key,
                    "n_differing_features_of_total": f"{diff_mask.sum()}/{len(diff_mask)}",
                    "sample_differing_features (name, train_val, test_val)": diffs,
                })

    print(f"\nof the {len(leaked)} identity-matched pairs:")
    print(f"  feature vectors BYTE-IDENTICAL (true exact duplicate, should have been "
          f"caught by drop_duplicates but wasn't): {n_identical}")
    print(f"  feature vectors DIFFER despite same identity (same flow_id/5-tuple/"
          f"timestamp, different computed features -- a raw-data quality issue, "
          f"not a dedup bug): {n_different}")

    print("\nsample of differing cases:")
    for s in sample_diffs:
        print(" ", s)

    # also check: do these identity keys appear MORE than once in the raw combined
    # pool overall (i.e. is this genuinely duplicate rows in the raw CSVs)?
    raw_dupe_counts = raw_identity.groupby(identity_cols, dropna=False).size()
    dup_keys = {k for k, c in raw_dupe_counts.items() if c > 1}
    leaked_keys_in_raw_dupes = sum(1 for _, _, key in leaked if key in dup_keys)
    print(f"\nof the {len(leaked)} leaked identity keys, {leaked_keys_in_raw_dupes} "
          f"correspond to an identity key that appears >1 time in the RAW combined "
          f"pool of {len(raw_df)} rows BEFORE any cleaning -- i.e. the raw CIC-IDS2017 "
          f"release itself contains repeated/overlapping flow records under this identity.")


if __name__ == "__main__":
    main()
