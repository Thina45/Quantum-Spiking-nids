#!/usr/bin/env python3
"""Finite-shot sensitivity sweep (R1#6, R3#8), simulator only -- no hardware.

Repeats the noisy forward pass at a range of finite shot budgets, 20 trials
each with a different sampling seed, to directly answer R3#8's ask for
"repeated finite-shot runs ... would be informative":

  Part A (single-flow): the SAME flow used in the original ibm_fez hardware
  run -- unsw_nb15, seed-42 checkpoint, orig_test_index=7409 (flow 0 of the
  budgeted run, see artifacts/qsnn_unsw_v2/ibm_hardware_run/
  ibm_hardware_run_budgeted.json) -- so this is directly comparable to the
  hardware score (0.999) vs. the exact simulator score (0.956) already on
  record for that flow.

  Part B (small batch): the first 100 flows of the existing 2000-row
  unsw_nb15 noisesub subsample, same checkpoint, to see how shot noise
  affects aggregate F1/recall/FPR rather than one anecdotal flow.

Switching from exact (shots=None) to finite shots is a config-only change:
NoiseConfig(backend="analytic", shots=N) uses PennyLane's default.mixed
device, which samples with finite shots when shots is not None. Setting
depolarizing/amplitude_damping/phase_damping to 0 isolates pure shot noise
(no hardware-noise channel), for a fair comparison against the shots=None
baseline -- no code changes needed anywhere in qsnn/.

    python -u scripts/finite_shot_sweep.py
"""
from __future__ import annotations

import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

torch.set_num_threads(6)

from qsnn.config import Config
from qsnn.data.preprocess import load_bundle
from qsnn.engine import evaluate, make_loaders, resolve_device, set_seed
from qsnn.metrics import detection_metrics
from qsnn.models.qsnn import build_model
from qsnn.utils import banner

OUT_DIR = "results/revision/finite_shot_sweep"
OUT_CSV = os.path.join(OUT_DIR, "finite_shot_sweep.csv")

CONFIG_PATH = "configs/unsw_nb15.yaml"
CHECKPOINT_PATH = "artifacts/qsnn_unsw_v2/final.pt"
BUNDLE_PATH = "data/processed/unsw_nb15.npz"
NOISESUB_PATH = "data/processed/unsw_nb15_noisesub.npz"

ORIG_TEST_INDEX = 7409          # same flow as the ibm_fez hardware run
N_TRIALS = 20
SHOT_BUDGETS = [8, 16, 32, 64, 96, 128, 256]
BATCH_SIZE = 100                # first 100 flows of the noisesub subsample

FIELDS = ["run_type", "shots", "trial", "orig_test_index", "y_true", "pred",
          "prob_class0", "prob_class1", "n_samples", "accuracy", "f1",
          "recall", "fpr", "roc_auc", "eval_seconds"]


def already_done(out_csv: str, run_type: str, shots: int, trial: int) -> bool:
    if not os.path.exists(out_csv):
        return False
    with open(out_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if (row["run_type"] == run_type and int(row["shots"]) == shots
                    and int(row["trial"]) == trial):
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


def build_finite_shot_model(shots: int, trial_seed: int):
    cfg = Config.from_yaml(CONFIG_PATH).override({"train.seed": 42})
    set_seed(42)
    cfg.noise.enabled = True
    cfg.noise.backend = "analytic"
    cfg.noise.depolarizing = 0.0
    cfg.noise.amplitude_damping = 0.0
    cfg.noise.phase_damping = 0.0
    cfg.noise.shots = shots
    return cfg


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    print(banner("FINITE-SHOT SENSITIVITY SWEEP (simulator only, no hardware)"), flush=True)

    device = resolve_device("cpu")
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)

    # ---- Part A: single flow, same as the ibm_fez hardware run ----
    bundle_full = load_bundle(BUNDLE_PATH)
    y_true_flow = int(bundle_full.y_test[ORIG_TEST_INDEX])
    x_flow = torch.as_tensor(
        bundle_full.X_test[ORIG_TEST_INDEX:ORIG_TEST_INDEX + 1], dtype=torch.float32
    ).to(device)

    for shots in SHOT_BUDGETS:
        for trial in range(N_TRIALS):
            if already_done(OUT_CSV, "flow", shots, trial):
                print(f"[skip] flow shots={shots} trial={trial}", flush=True)
                continue

            cfg = build_finite_shot_model(shots, trial)
            cfg.model.n_classes = bundle_full.n_classes
            np.random.seed(1000 * shots + trial)  # vary only the shot-sampling draw
            model = build_model(cfg, bundle_full.n_features)
            model.load_state_dict(state, strict=True)
            model.to(device)
            model.eval()

            t0 = time.time()
            with torch.no_grad():
                logits = model(x_flow)
            elapsed = time.time() - t0
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
            pred = int(probs.argmax())

            row = {
                "run_type": "flow", "shots": shots, "trial": trial,
                "orig_test_index": ORIG_TEST_INDEX, "y_true": y_true_flow,
                "pred": pred, "prob_class0": float(probs[0]), "prob_class1": float(probs[1]),
                "n_samples": 1, "accuracy": None, "f1": None, "recall": None,
                "fpr": None, "roc_auc": None, "eval_seconds": round(elapsed, 2),
            }
            append_row(row, OUT_CSV)
            print(f"[done] flow shots={shots:<4} trial={trial:<2} pred={pred} "
                  f"prob0={probs[0]:.4f} ({elapsed:.2f}s) -> {OUT_CSV}", flush=True)

    # ---- Part B: small batch, aggregate detection metrics ----
    bundle_batch = load_bundle(NOISESUB_PATH)
    x_batch = torch.as_tensor(
        bundle_batch.X_test[:BATCH_SIZE], dtype=torch.float32
    ).to(device)
    y_batch = bundle_batch.y_test[:BATCH_SIZE]

    for shots in SHOT_BUDGETS:
        for trial in range(N_TRIALS):
            if already_done(OUT_CSV, "batch", shots, trial):
                print(f"[skip] batch shots={shots} trial={trial}", flush=True)
                continue

            cfg = build_finite_shot_model(shots, trial)
            cfg.model.n_classes = bundle_batch.n_classes
            np.random.seed(2000 * shots + trial)
            model = build_model(cfg, bundle_batch.n_features)
            model.load_state_dict(state, strict=True)
            model.to(device)
            model.eval()

            t0 = time.time()
            with torch.no_grad():
                logits = model(x_batch)
            elapsed = time.time() - t0
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = probs.argmax(1)
            m = detection_metrics(y_batch, preds, probs[:, 1])

            row = {
                "run_type": "batch", "shots": shots, "trial": trial,
                "orig_test_index": None, "y_true": None, "pred": None,
                "prob_class0": None, "prob_class1": None,
                "n_samples": BATCH_SIZE, "accuracy": m.get("accuracy"),
                "f1": m.get("f1"), "recall": m.get("recall"), "fpr": m.get("fpr"),
                "roc_auc": m.get("roc_auc"), "eval_seconds": round(elapsed, 2),
            }
            append_row(row, OUT_CSV)
            print(f"[done] batch shots={shots:<4} trial={trial:<2} "
                  f"f1={m.get('f1'):.4f} fpr={m.get('fpr'):.4f} "
                  f"({elapsed:.2f}s) -> {OUT_CSV}", flush=True)

    print(banner("FINITE-SHOT SWEEP COMPLETE"), flush=True)


if __name__ == "__main__":
    main()
