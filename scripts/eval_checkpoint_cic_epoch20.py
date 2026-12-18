#!/usr/bin/env python3
"""Evaluate the CIC-IDS2017 day-disjoint QSNN run's epoch-20 checkpoint as the
final Priority 8 result for that combo, instead of letting it run to epoch 30.

Why: the day-disjoint train pool (~358,908 rows after undersampling) is ~4x
the pooled-split path's capped 200,000-row pool, so each epoch costs ~4x as
long (~2h vs ~30min) -- running to epoch 30 would take ~60h, well past the
Dec 22 deadline. This stops the clock at epoch 20 (a real, already-saved
checkpoint from the running training process -- it is not killed before this
checkpoint exists) and reports that checkpoint's held-out performance.

This result is NOT directly comparable to the 30-epoch headline/pooled-split
protocol without the epoch-count caveat -- flag this explicitly wherever the
number is reported (response letter, tracker, manuscript).

Does not touch the UNSW official-split run or the running CIC process's
training loop; reads last.pt only after it has stopped being written to
(i.e. after the process is killed).

    python -u scripts/eval_checkpoint_cic_epoch20.py
"""
from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from qsnn.config import Config
from qsnn.data.preprocess import build_dataset_presplit
from qsnn.engine import full_evaluation, make_loaders, set_seed
from qsnn.models.qsnn import build_model
from qsnn.utils import banner, save_json

DATASET = "cicids2017"
SEED = 42
CONFIG_PATH = "configs/cicids2017.yaml"
RUN_NAME = f"official_{DATASET}_qsnn_seed{SEED}"
ARTIFACT_DIR = "artifacts/official_split"
CKPT_PATH = os.path.join(ARTIFACT_DIR, RUN_NAME, "last.pt")

OUT_CSV = "results/revision/official_split/official_split.csv"
FIELDS = [
    "dataset", "seed", "model", "split_kind", "accuracy", "f1", "recall",
    "fpr", "roc_auc", "n_train", "n_val", "n_test", "train_seconds",
]


def append_row(row: dict, out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    write_header = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    print(banner("CIC day-disjoint QSNN: evaluating epoch-20 checkpoint "
                  "(stopped early, see script docstring)"), flush=True)

    if not os.path.exists(CKPT_PATH):
        print(f"[error] checkpoint not found: {CKPT_PATH}")
        sys.exit(1)

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    ckpt_epoch = ckpt.get("epoch")
    print(f"[checkpoint] {CKPT_PATH} -> epoch={ckpt_epoch}, val_f1={ckpt.get('val_f1')}")
    if ckpt_epoch != 20:
        print(f"[warn] checkpoint epoch is {ckpt_epoch}, not 20 -- "
              f"re-run once the epoch-20 checkpoint has actually landed.")

    cfg = Config.from_yaml(CONFIG_PATH).override({
        "train.seed": SEED, "data.seed": SEED,
        "train.run_name": RUN_NAME, "train.out_dir": ARTIFACT_DIR,
    })
    set_seed(SEED)

    bundle = build_dataset_presplit(cfg, verbose=False)
    cfg.model.n_classes = bundle.n_classes
    model = build_model(cfg, bundle.n_features)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    loaders = make_loaders(bundle, cfg)

    res = full_evaluation(model, loaders, cfg, bundle)
    m = res["detection"]

    row = {
        "dataset": DATASET, "seed": SEED, "model": "qsnn",
        "split_kind": "day_disjoint_mon-thu_vs_fri_EPOCH20_OF_30_TIME_BOXED",
        "accuracy": m.get("accuracy"), "f1": m.get("f1"),
        "recall": m.get("recall"), "fpr": m.get("fpr"), "roc_auc": m.get("roc_auc"),
        "n_train": int(len(bundle.y_train)), "n_val": int(len(bundle.y_val)),
        "n_test": int(len(bundle.y_test)), "train_seconds": None,
    }
    append_row(row, OUT_CSV)

    out_dir = os.path.join(ARTIFACT_DIR, RUN_NAME)
    save_json({"config": cfg.to_dict(), "result": res,
               "note": "stopped at epoch 20/30 -- day-disjoint train pool is "
                       "~4x the pooled path's capped size, ~2h/epoch vs "
                       "~30min/epoch; not directly comparable to the "
                       "30-epoch headline protocol without this caveat"},
              os.path.join(out_dir, "results_epoch20.json"))

    print(f"[done] {DATASET} seed={SEED} model=qsnn epoch=20/30 "
          f"f1={m.get('f1'):.4f} fpr={m.get('fpr'):.4f} recall={m.get('recall'):.4f} "
          f"-> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
