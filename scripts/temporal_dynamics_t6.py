#!/usr/bin/env python3
"""Temporal-dynamics sweep -- BOUNDED, PARTIAL slice only (not the full suite).

Scope (explicitly reduced, agreed in-session): timesteps=6 only, UNSW-NB15
(faster per-epoch than CIC-IDS2017), QSNN, seed 42, 15 epochs (not 30),
pooled split (headline protocol), vs. the existing timesteps=12 baseline
already on record (artifacts/qsnn_unsw_v2/history.json).

This answers ONLY "does less temporal resolution (T=6 vs T=12) hurt
detection" -- it does NOT answer "does more (T=24) help", and it is NOT the
full temporal-dynamics suite (non-spiking/static-encoding comparison,
leak/reset sweep). Those remain explicitly deferred:
  - T=24 alone: ~12h estimated (not run this cycle, cost given, not omitted)
  - full suite: 200+h estimated (out of reach before Dec 22)
Report this result as partial evidence only, per the response-letter framing
agreed with the user -- do not present it as "temporal dynamics resolved".

Per-epoch checkpointing via qsnn.engine.train's resume_path mechanism.

    python -u scripts/temporal_dynamics_t6.py --threads 4
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from qsnn.config import Config
from qsnn.data.preprocess import build_dataset
from qsnn.engine import full_evaluation, make_loaders, set_seed, train
from qsnn.models.qsnn import build_model
from qsnn.utils import banner, save_json

CONFIG_PATH = "configs/unsw_nb15.yaml"
SEED = 42
TIMESTEPS = 6
EPOCHS = 15
RUN_NAME = f"temporal_unsw_nb15_qsnn_seed{SEED}_t{TIMESTEPS}"
ARTIFACT_DIR = "artifacts/temporal_dynamics"

OUT_DIR = "results/revision/temporal_dynamics"
OUT_CSV = os.path.join(OUT_DIR, "temporal_dynamics.csv")
FIELDS = ["dataset", "seed", "timesteps", "epochs", "accuracy", "f1",
          "recall", "fpr", "roc_auc", "n_train", "n_val", "n_test", "train_seconds"]


def already_done() -> bool:
    if not os.path.exists(OUT_CSV):
        return False
    with open(OUT_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            if int(row["timesteps"]) == TIMESTEPS and int(row["seed"]) == SEED:
                return True
    return False


def append_row(row: dict) -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    write_header = not os.path.exists(OUT_CSV)
    with open(OUT_CSV, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    print(banner(f"TEMPORAL-DYNAMICS SWEEP (PARTIAL): unsw_nb15 T={TIMESTEPS} "
                 f"seed={SEED} epochs={EPOCHS} -- T=24 and full suite deferred"),
          flush=True)

    if already_done():
        print(f"[skip] T={TIMESTEPS} seed={SEED} already in {OUT_CSV}")
        return

    cfg = Config.from_yaml(CONFIG_PATH).override({
        "train.seed": SEED, "data.seed": SEED,
        "train.run_name": RUN_NAME, "train.out_dir": ARTIFACT_DIR,
        "train.epochs": EPOCHS, "encoding.timesteps": TIMESTEPS,
    })
    set_seed(SEED)

    resume_path = os.path.join(ARTIFACT_DIR, RUN_NAME, "last.pt")
    if os.path.exists(resume_path):
        print(f"[resume] found {resume_path}", flush=True)
    else:
        print(f"[start] unsw_nb15 seed={SEED} timesteps={TIMESTEPS} epochs={EPOCHS}", flush=True)
    t0 = time.time()

    bundle = build_dataset(cfg, verbose=False)
    cfg.model.n_classes = bundle.n_classes
    model = build_model(cfg, bundle.n_features)
    loaders = make_loaders(bundle, cfg)

    model, hist = train(model, loaders, cfg, bundle.class_weights, bundle.n_classes,
                        resume_path=resume_path)
    res = full_evaluation(model, loaders, cfg, bundle)
    m = res["detection"]
    elapsed = time.time() - t0

    row = {
        "dataset": "unsw_nb15", "seed": SEED, "timesteps": TIMESTEPS, "epochs": EPOCHS,
        "accuracy": m.get("accuracy"), "f1": m.get("f1"),
        "recall": m.get("recall"), "fpr": m.get("fpr"), "roc_auc": m.get("roc_auc"),
        "n_train": int(len(bundle.y_train)), "n_val": int(len(bundle.y_val)),
        "n_test": int(len(bundle.y_test)), "train_seconds": round(elapsed, 1),
    }
    append_row(row)

    out_dir = os.path.join(ARTIFACT_DIR, RUN_NAME)
    os.makedirs(out_dir, exist_ok=True)
    save_json({"config": cfg.to_dict(), "result": res}, os.path.join(out_dir, "results.json"))
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict()},
               os.path.join(out_dir, "final.pt"))

    print(f"[done] unsw_nb15 seed={SEED} timesteps={TIMESTEPS} "
          f"f1={m.get('f1'):.4f} fpr={m.get('fpr'):.4f} recall={m.get('recall'):.4f} "
          f"({elapsed/60:.1f} min) -> {OUT_CSV}", flush=True)
    print(banner("TEMPORAL-DYNAMICS T=6 COMPLETE (partial slice only)"), flush=True)


if __name__ == "__main__":
    main()
