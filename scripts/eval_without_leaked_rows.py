#!/usr/bin/env python3
"""Recompute QSNN-NIDS's CIC-IDS2017 test metrics with the identity-leaked
test rows excluded, for seeds 42, 7, 13 (the noise-sweep set). Forward-pass
evaluation only on already-trained checkpoints -- no retraining.

For each seed, rebuilds that seed's own train/test split (same seed drives
both model init and the data split, as in the original runs), identifies
that seed's own identity-leaked test rows (full flow_id+5-tuple+timestamp
match against that seed's own training rows -- the leaked set is
split-specific, not reused across seeds), then evaluates the seed's existing
checkpoint on the full test set and again with the leaked rows removed.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from qsnn.config import Config
from qsnn.data.datasets import load_raw
from qsnn.data.preprocess import clean_frame, encode_features, extract_labels, make_scaler
from qsnn.engine import resolve_device, set_seed
from qsnn.metrics import detection_metrics
from qsnn.models.qsnn import build_model

OUT_DIR = "results/revision/leak_impact"
CHECKPOINTS = {
    42: "artifacts/qsnn_cicids2017_v1/final.pt",
    7: "artifacts/qsnn_cicids2017_seed7/final.pt",
    13: "artifacts/qsnn_cicids2017_seed13/final.pt",
}
IDENTITY_COLS = ["flow_id", "source_ip", "destination_ip", "source_port",
                 "destination_port", "timestamp"]


def build_split_with_identity(seed: int, config_path: str):
    cfg = Config.from_yaml(config_path).override({"train.seed": seed, "data.seed": seed})
    d = cfg.data
    set_seed(seed)

    raw_df, spec = load_raw(d.dataset, d.root, d.max_rows, seed)
    raw_identity = raw_df[IDENTITY_COLS].copy()

    df_clean = clean_frame(raw_df, spec)
    X_df, y, class_names = extract_labels(df_clean, spec, d.binary, d.min_class_count)
    idx = X_df.index.to_numpy()
    X, _ = encode_features(X_df, spec)

    strat = y if np.bincount(y).min() >= 2 else None
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, idx, test_size=d.test_size, random_state=seed, stratify=strat)
    strat2 = y_tr if np.bincount(y_tr).min() >= 2 else None
    val_frac = d.val_size / (1.0 - d.test_size)
    X_tr, X_va, y_tr, y_va, idx_tr, idx_va = train_test_split(
        X_tr, y_tr, idx_tr, test_size=val_frac, random_state=seed, stratify=strat2)

    if d.balance == "undersample":
        from qsnn.data.preprocess import undersample
        X_tr, y_tr = undersample(X_tr, y_tr, seed)
        # undersample doesn't carry idx_tr through; identity-matching only needs
        # the TEST side's identity and the FULL (pre-undersample) train identity
        # set, since undersampling only removes rows, never adds new identities.

    scaler = make_scaler(d.scaler, seed).fit(X_tr)
    X_tr_s, X_va_s, X_te_s = (scaler.transform(a).astype(np.float32) for a in (X_tr, X_va, X_te))

    if d.select_k and 0 < d.select_k < X_tr_s.shape[1]:
        sub = min(len(X_tr_s), 20_000)
        rng = np.random.default_rng(seed)
        s = rng.choice(len(X_tr_s), size=sub, replace=False)
        mi = mutual_info_classif(X_tr_s[s], y_tr[s], random_state=seed)
        keep = np.sort(np.argsort(mi)[::-1][:d.select_k])
        X_tr_s, X_va_s, X_te_s = X_tr_s[:, keep], X_va_s[:, keep], X_te_s[:, keep]

    if d.reducer == "pca" and X_tr_s.shape[1] > d.n_features:
        pca = PCA(n_components=d.n_features, random_state=seed, whiten=False).fit(X_tr_s)
        X_tr_s, X_va_s, X_te_s = (pca.transform(a).astype(np.float32) for a in (X_tr_s, X_va_s, X_te_s))

    # final squash into [0,1] for spike/angle encoding -- matches
    # qsnn/data/preprocess.py:310-312 exactly (was missing before, which
    # caused the model to see unbounded, out-of-distribution inputs)
    final = MinMaxScaler(feature_range=(0.0, 1.0)).fit(X_tr_s)
    X_tr_s, X_va_s, X_te_s = (np.clip(final.transform(a), 0.0, 1.0).astype(np.float32)
                              for a in (X_tr_s, X_va_s, X_te_s))

    # identity keys: train side uses idx_tr (pre-undersample row identities --
    # undersampling only drops rows, so "was this identity ever in train" is
    # unaffected by which subset survived undersampling)
    train_keys = set(map(tuple, raw_identity.loc[idx_tr, IDENTITY_COLS].to_numpy()))
    test_keys = raw_identity.loc[idx_te, IDENTITY_COLS].to_numpy()
    leaked_mask = np.array([tuple(row) in train_keys for row in test_keys])

    return cfg, X_te_s, y_te, leaked_mask, class_names


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []

    for seed, ckpt_path in CHECKPOINTS.items():
        print(f"=== seed {seed} ===")
        cfg, X_te, y_te, leaked_mask, class_names = build_split_with_identity(
            seed, "configs/cicids2017.yaml")
        cfg.model.n_classes = len(class_names)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        model = build_model(cfg, X_te.shape[1])
        model.load_state_dict(state, strict=True)
        device = resolve_device(cfg.train.device)
        model.to(device)
        model.eval()

        with torch.no_grad():
            Xt = torch.as_tensor(X_te, dtype=torch.float32).to(device)
            probs = torch.softmax(model(Xt), dim=-1).cpu().numpy()
        y_pred = probs.argmax(1)

        m_full = detection_metrics(y_te, y_pred, probs, n_classes=len(class_names))

        keep = ~leaked_mask
        m_clean = detection_metrics(y_te[keep], y_pred[keep], probs[keep], n_classes=len(class_names))

        n_leaked = int(leaked_mask.sum())
        row = {
            "seed": seed, "n_test_total": len(y_te), "n_leaked_rows_removed": n_leaked,
            "pct_leaked": 100.0 * n_leaked / len(y_te),
            "accuracy_full": m_full["accuracy"], "accuracy_without_leaked": m_clean["accuracy"],
            "f1_full": m_full["f1"], "f1_without_leaked": m_clean["f1"],
            "roc_auc_full": m_full.get("roc_auc"), "roc_auc_without_leaked": m_clean.get("roc_auc"),
            "fpr_full": m_full["fpr"], "fpr_without_leaked": m_clean["fpr"],
        }
        rows.append(row)
        print(f"  n_test={len(y_te)}  leaked={n_leaked} ({row['pct_leaked']:.2f}%)")
        print(f"  accuracy: {m_full['accuracy']:.4f} -> {m_clean['accuracy']:.4f}  "
              f"(delta {m_clean['accuracy']-m_full['accuracy']:+.4f})")
        print(f"  f1:       {m_full['f1']:.4f} -> {m_clean['f1']:.4f}  "
              f"(delta {m_clean['f1']-m_full['f1']:+.4f})")
        print(f"  roc_auc:  {m_full.get('roc_auc'):.4f} -> {m_clean.get('roc_auc'):.4f}  "
              f"(delta {m_clean.get('roc_auc')-m_full.get('roc_auc'):+.4f})")
        print(f"  fpr:      {m_full['fpr']:.4f} -> {m_clean['fpr']:.4f}  "
              f"(delta {m_clean['fpr']-m_full['fpr']:+.4f})")

    with open(os.path.join(OUT_DIR, "leak_impact.json"), "w") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\n[io] saved -> {OUT_DIR}/leak_impact.json")


if __name__ == "__main__":
    main()
