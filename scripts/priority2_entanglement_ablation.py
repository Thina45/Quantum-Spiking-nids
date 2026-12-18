#!/usr/bin/env python3
"""Priority 2 (R3): entanglement-free ablation.

Replaces the trainable entangling ansatz (StronglyEntanglingLayers, with
CNOT coupling) inside every QLIF neuron population with independent
per-qubit RY+RZ rotations only (ansatz="none" in qsnn/models/qlif.py,
_ansatz()) -- no CNOT, no cross-qubit coupling at all. Everything else
(data, split, seed, encoding, training schedule) is identical to the main
QSNN runs. This isolates what coupling the qubit population (vs. N
independent qubits) buys over the classical-LIF control.

Trains + evaluates fresh for each (dataset, seed) pair -- no baselines, no
noise sweep, just the ideal-device QSNN test-set metrics, written out
incrementally (one combo's row the instant that combo finishes, so a crash
loses at most the in-progress combo).

    python -u scripts/priority2_entanglement_ablation.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from qsnn.config import Config
from qsnn.data.preprocess import build_dataset
from qsnn.engine import full_evaluation, make_loaders, set_seed, train
from qsnn.models.qsnn import build_model
from qsnn.utils import banner, save_json

OUT_DIR = "results/revision/entanglement_free_ablation"
OUT_CSV = os.path.join(OUT_DIR, "entanglement_free_ablation.csv")
ARTIFACT_DIR = "artifacts/entanglement_free_ablation"

DATASETS = {"unsw_nb15": "configs/unsw_nb15.yaml", "cicids2017": "configs/cicids2017.yaml"}
SEEDS = [42, 7, 13]

FIELDS = [
    "dataset", "seed", "ansatz", "accuracy", "f1", "recall", "fpr", "roc_auc",
    "train_seconds", "n_qubits", "ansatz_layers", "quantum_params",
]


def already_done(out_csv: str, dataset: str, seed: int) -> bool:
    if not os.path.exists(out_csv):
        return False
    with open(out_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["dataset"] == dataset and int(row["seed"]) == seed:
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


def main() -> None:
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", type=int, default=0,
                    help="0-indexed worker id; this worker claims combos "
                         "where combo_index modulo num_workers equals worker_id")
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--combos", default=None,
                    help="explicit override, comma-separated dataset:seed pairs, "
                         "e.g. 'cicids2017:42' -- bypasses --worker-id/--num-workers "
                         "round-robin splitting entirely")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    os.makedirs(OUT_DIR, exist_ok=True)

    if a.combos:
        my_combos = []
        for pair in a.combos.split(","):
            dataset, seed_str = pair.split(":")
            my_combos.append((dataset, DATASETS[dataset], int(seed_str)))
        print(banner(f"PRIORITY 2: ENTANGLEMENT-FREE ABLATION  "
                     f"(explicit combos={a.combos}, threads={a.threads})"), flush=True)
    else:
        all_combos = [(dataset, config_path, seed)
                      for dataset, config_path in DATASETS.items() for seed in SEEDS]
        my_combos = [c for i, c in enumerate(all_combos) if i % a.num_workers == a.worker_id]
        print(banner(f"PRIORITY 2: ENTANGLEMENT-FREE ABLATION  "
                     f"(worker {a.worker_id}/{a.num_workers}, threads={a.threads})"), flush=True)

    for dataset, config_path, seed in my_combos:
            if already_done(OUT_CSV, dataset, seed):
                print(f"[skip] {dataset} seed={seed} already in {OUT_CSV}", flush=True)
                continue

            run_name = f"entfree_{dataset}_seed{seed}"
            cfg = Config.from_yaml(config_path).override({
                "train.seed": seed, "data.seed": seed,
                "model.ansatz": "none",
                "train.run_name": run_name,
                "train.out_dir": ARTIFACT_DIR,
            })
            set_seed(seed)

            resume_path = os.path.join(ARTIFACT_DIR, run_name, "last.pt")
            if os.path.exists(resume_path):
                print(f"[resume] {dataset} seed={seed} -> found {resume_path}", flush=True)
            else:
                print(f"[start] {dataset} seed={seed} ansatz=none", flush=True)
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

            specs = model.qlif_layers[0].circuit_specs() if model.qlif_layers else {}
            row = {
                "dataset": dataset, "seed": seed, "ansatz": "none",
                "accuracy": m.get("accuracy"), "f1": m.get("f1"),
                "recall": m.get("recall"), "fpr": m.get("fpr"),
                "roc_auc": m.get("roc_auc"),
                "train_seconds": round(elapsed, 1),
                "n_qubits": specs.get("n_qubits"),
                "ansatz_layers": specs.get("ansatz_layers"),
                "quantum_params": specs.get("quantum_params"),
            }
            append_row(row, OUT_CSV)

            out_dir = os.path.join(ARTIFACT_DIR, cfg.train.run_name)
            os.makedirs(out_dir, exist_ok=True)
            save_json({"config": cfg.to_dict(), "qsnn": res}, os.path.join(out_dir, "results.json"))
            torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict()},
                       os.path.join(out_dir, "final.pt"))

            print(f"[done] {dataset} seed={seed}  f1={m.get('f1'):.4f}  "
                  f"fpr={m.get('fpr'):.4f}  roc_auc={m.get('roc_auc'):.4f}  "
                  f"({elapsed/60:.1f} min)  -> {OUT_CSV}", flush=True)

    print(banner("PRIORITY 2 COMPLETE"), flush=True)


if __name__ == "__main__":
    main()
