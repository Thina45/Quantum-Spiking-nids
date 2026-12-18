#!/usr/bin/env python3
"""Priority 8: official/day-disjoint split re-evaluation (R1#5, R2#4, R3#1, R4).

Re-evaluates on the official UNSW-NB15 train/test split (as shipped,
UNSW_NB15_training-set.csv / testing-set.csv) and a day-disjoint CIC-IDS2017
split (train Monday-Thursday, test Friday) instead of the pooled-then-
resplit approach used for the headline results -- see
qsnn.data.preprocess.build_dataset_presplit, which fits every transform
(categorical buckets, imputation medians, scaler, MI filter, PCA) on the
train pool only, same no-leakage discipline as build_dataset, anchored to
the real split boundary instead of a random one.

Note: for CIC-IDS2017, Friday's three attack families (Bot, DDoS, PortScan)
never appear in the Monday-Thursday train pool, and vice versa for the
train-only families (Patator, DoS variants, WebAttack, Infiltration,
Heartbleed). Under binary labelling this is still trainable (benign vs.
attack), and this functionally doubles as the "unseen-attack-family"
generalisation test -- frame it that way in the response letter rather than
as a plain distribution-shift check.

Scope (time-boxed against the Dec 22 deadline, matching the precedent
already accepted for Priority 2's seed-42-only cut): seed 42 only, both
datasets, QSNN-NIDS (quantum) + the matched classical SNN baseline each.

Per-combo incremental checkpointing (results.json skip-if-present, last.pt
per-epoch resume via qsnn.engine.train's existing resume_path mechanism --
wired in from the start this time, not added after a crash).

    python -u scripts/priority8_official_split.py --combos unsw_nb15:42 --threads 3
    python -u scripts/priority8_official_split.py --combos cicids2017:42 --threads 3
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
from qsnn.data.preprocess import build_dataset_presplit
from qsnn.engine import full_evaluation, make_loaders, set_seed, train
from qsnn.models.classical_snn import build_classical_snn_model
from qsnn.models.qsnn import build_model
from qsnn.utils import banner, save_json

OUT_DIR = "results/revision/official_split"
OUT_CSV = os.path.join(OUT_DIR, "official_split.csv")
ARTIFACT_DIR = "artifacts/official_split"

DATASETS = {"unsw_nb15": "configs/unsw_nb15.yaml", "cicids2017": "configs/cicids2017.yaml"}
SEEDS = [42]
MODELS = ["qsnn", "classical_snn"]

FIELDS = [
    "dataset", "seed", "model", "split_kind", "accuracy", "f1", "recall",
    "fpr", "roc_auc", "n_train", "n_val", "n_test", "train_seconds",
]


def already_done(out_csv: str, dataset: str, seed: int, model_kind: str) -> bool:
    if not os.path.exists(out_csv):
        return False
    with open(out_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if (row["dataset"] == dataset and int(row["seed"]) == seed
                    and row["model"] == model_kind):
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


def run_one(dataset: str, config_path: str, seed: int, model_kind: str,
            sanity_epochs: int = 0) -> None:
    out_csv = OUT_CSV if not sanity_epochs else os.path.join(OUT_DIR, "sanity_check.csv")
    if already_done(out_csv, dataset, seed, model_kind):
        print(f"[skip] {dataset} seed={seed} model={model_kind} already in {out_csv}", flush=True)
        return

    split_kind = "official" if dataset == "unsw_nb15" else "day_disjoint_mon-thu_vs_fri"
    run_name = f"official_{dataset}_{model_kind}_seed{seed}"
    if sanity_epochs:
        run_name += "_sanity"
    cfg = Config.from_yaml(config_path).override({
        "train.seed": seed, "data.seed": seed,
        "train.run_name": run_name, "train.out_dir": ARTIFACT_DIR,
    })
    if sanity_epochs:
        cfg.train.epochs = sanity_epochs
    set_seed(seed)

    resume_path = os.path.join(ARTIFACT_DIR, run_name, "last.pt")
    if os.path.exists(resume_path):
        print(f"[resume] {dataset} seed={seed} model={model_kind} -> found {resume_path}", flush=True)
    else:
        print(f"[start] {dataset} seed={seed} model={model_kind} split={split_kind}", flush=True)
    t0 = time.time()

    bundle = build_dataset_presplit(cfg, verbose=False)
    cfg.model.n_classes = bundle.n_classes
    model = (build_model(cfg, bundle.n_features) if model_kind == "qsnn"
             else build_classical_snn_model(cfg, bundle.n_features))
    loaders = make_loaders(bundle, cfg)

    model, hist = train(model, loaders, cfg, bundle.class_weights, bundle.n_classes,
                        resume_path=resume_path)
    res = full_evaluation(model, loaders, cfg, bundle)
    m = res["detection"]
    elapsed = time.time() - t0

    row = {
        "dataset": dataset, "seed": seed, "model": model_kind, "split_kind": split_kind,
        "accuracy": m.get("accuracy"), "f1": m.get("f1"),
        "recall": m.get("recall"), "fpr": m.get("fpr"), "roc_auc": m.get("roc_auc"),
        "n_train": int(len(bundle.y_train)), "n_val": int(len(bundle.y_val)),
        "n_test": int(len(bundle.y_test)), "train_seconds": round(elapsed, 1),
    }
    append_row(row, out_csv)

    out_dir = os.path.join(ARTIFACT_DIR, run_name)
    os.makedirs(out_dir, exist_ok=True)
    save_json({"config": cfg.to_dict(), "result": res}, os.path.join(out_dir, "results.json"))
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict()},
               os.path.join(out_dir, "final.pt"))
    print(f"[done] {dataset} seed={seed} model={model_kind} "
          f"f1={m.get('f1'):.4f} fpr={m.get('fpr'):.4f} "
          f"({elapsed/60:.1f} min) -> {out_csv}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", required=True,
                    help="comma-separated dataset:seed pairs, e.g. 'unsw_nb15:42' "
                         "-- runs both qsnn and classical_snn for each")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--sanity-epochs", type=int, default=0,
                    help="if >0, override train.epochs to this value for a quick check")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    os.makedirs(OUT_DIR, exist_ok=True)
    print(banner(f"PRIORITY 8: OFFICIAL/DAY-DISJOINT SPLIT  "
                 f"(combos={a.combos}, threads={a.threads}, "
                 f"sanity_epochs={a.sanity_epochs or 'off'})"), flush=True)

    my_combos = []
    for pair in a.combos.split(","):
        dataset, seed_str = pair.split(":")
        my_combos.append((dataset, DATASETS[dataset], int(seed_str)))

    for dataset, config_path, seed in my_combos:
        for model_kind in MODELS:
            run_one(dataset, config_path, seed, model_kind, sanity_epochs=a.sanity_epochs)

    print(banner("PRIORITY 8 COMPLETE"), flush=True)


if __name__ == "__main__":
    main()
