#!/usr/bin/env python3
"""R3#5 Task 1 prerequisite: recompute and SAVE per-flow y_true/y_pred/y_score
arrays for QSNN and the matched classical SNN, both datasets, all 5 seeds --
using the already-trained checkpoints. NO retraining, forward pass only
(same pattern as the CIC epoch-20 eval and the finite-shot sweep).

The existing results.json / history.json files only ever saved aggregate
detection metrics -- the raw per-flow scores were computed in memory during
evaluation and discarded. This recomputes them once and saves them so this
doesn't need to be redone for a future reviewer comment.

Output: results/revision/r3_filter_scores/<dataset>_<model>_seed<seed>.npz
with arrays y_true, y_pred, y_score (y_score is the full [N, n_classes]
softmax output, not just the positive-class column, so any downstream
analysis has the full distribution available).

    python -u scripts/recompute_scores_r3_filter.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from qsnn.config import Config
from qsnn.data.preprocess import build_dataset
from qsnn.engine import evaluate, make_loaders, resolve_device, set_seed
from qsnn.models.classical_snn import build_classical_snn_model
from qsnn.models.qsnn import build_model
from qsnn.utils import banner

OUT_DIR = "results/revision/r3_filter_scores"

SEEDS = [7, 13, 42, 99, 2024]
DATASETS = {"unsw_nb15": "configs/unsw_nb15.yaml", "cicids2017": "configs/cicids2017.yaml"}

# checkpoint path per (dataset, model, seed) -- headline pooled-split runs
CKPT_PATHS = {
    ("unsw_nb15", "qsnn", 42): "artifacts/qsnn_unsw_v2/final.pt",
    ("unsw_nb15", "qsnn", 7): "artifacts/qsnn_unsw_seed7/final.pt",
    ("unsw_nb15", "qsnn", 13): "artifacts/qsnn_unsw_seed13/final.pt",
    ("unsw_nb15", "qsnn", 99): "artifacts/qsnn_unsw_seed99/final.pt",
    ("unsw_nb15", "qsnn", 2024): "artifacts/qsnn_unsw_seed2024/final.pt",
    ("cicids2017", "qsnn", 42): "artifacts/qsnn_cicids2017_v1/final.pt",
    ("cicids2017", "qsnn", 7): "artifacts/qsnn_cicids2017_seed7/final.pt",
    ("cicids2017", "qsnn", 13): "artifacts/qsnn_cicids2017_seed13/final.pt",
    ("cicids2017", "qsnn", 99): "artifacts/qsnn_cicids2017_seed99/final.pt",
    ("cicids2017", "qsnn", 2024): "artifacts/qsnn_cicids2017_seed2024/final.pt",
}
for ds in DATASETS:
    for seed in SEEDS:
        CKPT_PATHS[(ds, "classical_snn", seed)] = (
            f"results/revision/classical_snn/runs/classical_snn_{ds}_seed{seed}/last.pt"
        )


def recompute_one(dataset: str, config_path: str, model_kind: str, seed: int) -> bool:
    key = (dataset, model_kind, seed)
    ckpt_path = CKPT_PATHS.get(key)
    if ckpt_path is None or not os.path.exists(ckpt_path):
        print(f"[skip] {dataset} {model_kind} seed={seed} -> no checkpoint at {ckpt_path}")
        return False

    out_path = os.path.join(OUT_DIR, f"{dataset}_{model_kind}_seed{seed}.npz")
    if os.path.exists(out_path):
        print(f"[skip] {out_path} already exists")
        return True

    cfg = Config.from_yaml(config_path).override({"train.seed": seed, "data.seed": seed})
    set_seed(seed)

    bundle = build_dataset(cfg, verbose=False)
    cfg.model.n_classes = bundle.n_classes
    device = resolve_device("cpu")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)

    model = (build_model(cfg, bundle.n_features) if model_kind == "qsnn"
             else build_classical_snn_model(cfg, bundle.n_features))
    model.load_state_dict(state, strict=True)
    model.to(device)

    loaders = make_loaders(bundle, cfg)
    m, y_true, y_pred, y_score = evaluate(model, loaders["test"], device, bundle.n_classes)

    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez_compressed(out_path, y_true=y_true, y_pred=y_pred, y_score=y_score)
    print(f"[done] {dataset} {model_kind} seed={seed}  f1={m.get('f1'):.4f}  "
          f"fpr={m.get('fpr'):.4f}  n={len(y_true)} -> {out_path}")
    return True


def main() -> None:
    print(banner("R3#5 Task 1: recompute + save per-flow scores "
                  "(forward pass only, no retraining)"), flush=True)
    for dataset, config_path in DATASETS.items():
        for model_kind in ("qsnn", "classical_snn"):
            for seed in SEEDS:
                recompute_one(dataset, config_path, model_kind, seed)
    print(banner("R3#5 SCORE RECOMPUTE COMPLETE"), flush=True)


if __name__ == "__main__":
    main()
