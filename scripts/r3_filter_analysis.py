#!/usr/bin/env python3
"""R3#5 Task 1: FPR-matched recall comparison + % flows forwarded.

Pure analysis over the saved per-flow score .npz files from
scripts/recompute_scores_r3_filter.py. No training, no model loading.

    python -u scripts/r3_filter_analysis.py
"""
from __future__ import annotations

import os

import numpy as np

SCORES_DIR = "results/revision/r3_filter_scores"
DATASETS = ["unsw_nb15", "cicids2017"]
SEEDS = [7, 13, 42, 99, 2024]


def load(dataset: str, model: str, seed: int):
    d = np.load(os.path.join(SCORES_DIR, f"{dataset}_{model}_seed{seed}.npz"))
    return d["y_true"], d["y_pred"], d["y_score"]


def fpr_at_threshold(y_true, pos_score, thr):
    pred = (pos_score >= thr).astype(int)
    neg = y_true == 0
    fp = ((pred == 1) & neg).sum()
    return fp / max(neg.sum(), 1)


def recall_at_fpr(y_true, pos_score, target_fpr):
    """Find the threshold achieving ~target_fpr on pos_score, return recall there."""
    order = np.argsort(-pos_score)  # descending score = descending predicted-positive rate
    sorted_scores = pos_score[order]
    sorted_true = y_true[order]
    neg_total = (y_true == 0).sum()
    pos_total = (y_true == 1).sum()
    if neg_total == 0 or pos_total == 0:
        return None, None
    # sweep thresholds = each unique score value, pick the one whose FPR is
    # closest to target_fpr from below (i.e. the most permissive threshold
    # that does not exceed the target FPR), standard two-stage-filter framing
    best_thr, best_fpr_diff, best_recall = None, None, None
    fp_count = 0
    tp_count = 0
    prev_score = None
    for i, (s, t) in enumerate(zip(sorted_scores, sorted_true)):
        if t == 0:
            fp_count += 1
        else:
            tp_count += 1
        cur_fpr = fp_count / neg_total
        cur_recall = tp_count / pos_total
        if prev_score is not None and s == prev_score:
            pass  # same threshold tie, keep scanning
        diff = cur_fpr - target_fpr
        if diff <= 1e-9:  # still at or below target
            best_thr, best_fpr_diff, best_recall = s, cur_fpr, cur_recall
        else:
            break
        prev_score = s
    if best_recall is None:
        return 0.0, 0.0
    return best_recall, best_fpr_diff


def pct_forwarded(y_pred) -> float:
    return float((y_pred == 1).mean() * 100)


def main() -> None:
    rows = []
    for dataset in DATASETS:
        for seed in SEEDS:
            try:
                yt_q, yp_q, ys_q = load(dataset, "qsnn", seed)
                yt_c, yp_c, ys_c = load(dataset, "classical_snn", seed)
            except FileNotFoundError as e:
                print(f"[skip] {dataset} seed={seed}: {e}")
                continue

            pos_q = ys_q[:, 1]
            pos_c = ys_c[:, 1]

            classical_fpr = fpr_at_threshold(yt_c, pos_c, 0.5)
            qsnn_fpr = fpr_at_threshold(yt_q, pos_q, 0.5)

            # QSNN recall matched to classical's FPR
            qsnn_recall_at_classical_fpr, achieved_fpr_1 = recall_at_fpr(
                yt_q, pos_q, classical_fpr)
            # classical recall matched to QSNN's FPR
            classical_recall_at_qsnn_fpr, achieved_fpr_2 = recall_at_fpr(
                yt_c, pos_c, qsnn_fpr)

            pct_fwd_q = pct_forwarded(yp_q)
            pct_fwd_c = pct_forwarded(yp_c)

            rows.append({
                "dataset": dataset, "seed": seed,
                "classical_fpr": classical_fpr, "qsnn_fpr": qsnn_fpr,
                "qsnn_recall_at_classical_fpr": qsnn_recall_at_classical_fpr,
                "classical_recall_at_qsnn_fpr": classical_recall_at_qsnn_fpr,
                "pct_forwarded_qsnn": pct_fwd_q, "pct_forwarded_classical": pct_fwd_c,
            })

    print(f"{'dataset':<12}{'seed':>6}{'cls_fpr':>10}{'qsnn_fpr':>10}"
          f"{'qsnn_rec@cls_fpr':>18}{'cls_rec@qsnn_fpr':>18}"
          f"{'%fwd_qsnn':>12}{'%fwd_cls':>10}")
    for r in rows:
        print(f"{r['dataset']:<12}{r['seed']:>6}{r['classical_fpr']:>10.4f}"
              f"{r['qsnn_fpr']:>10.4f}{r['qsnn_recall_at_classical_fpr']:>18.4f}"
              f"{r['classical_recall_at_qsnn_fpr']:>18.4f}"
              f"{r['pct_forwarded_qsnn']:>12.2f}{r['pct_forwarded_classical']:>10.2f}")

    print("\n--- means per dataset ---")
    for dataset in DATASETS:
        sub = [r for r in rows if r["dataset"] == dataset]
        if not sub:
            continue
        n = len(sub)
        print(f"{dataset}:")
        print(f"  mean classical_fpr               = {np.mean([r['classical_fpr'] for r in sub]):.4f}")
        print(f"  mean qsnn_fpr                     = {np.mean([r['qsnn_fpr'] for r in sub]):.4f}")
        print(f"  mean qsnn_recall@classical_fpr    = {np.mean([r['qsnn_recall_at_classical_fpr'] for r in sub]):.4f}")
        print(f"  mean classical_recall@qsnn_fpr    = {np.mean([r['classical_recall_at_qsnn_fpr'] for r in sub]):.4f}")
        print(f"  mean %%forwarded (qsnn)            = {np.mean([r['pct_forwarded_qsnn'] for r in sub]):.2f}")
        print(f"  mean %%forwarded (classical)       = {np.mean([r['pct_forwarded_classical'] for r in sub]):.2f}")


if __name__ == "__main__":
    main()
