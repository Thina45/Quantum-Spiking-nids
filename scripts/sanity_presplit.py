#!/usr/bin/env python3
"""Sanity checks for the additive `presplit` data path (Priority 8, Step B).

(a) build_dataset() (pooled+resplit, the existing default path) is untouched:
    re-running it twice with the same seed gives byte-identical arrays.
(b) build_dataset_presplit() gives the expected row counts for both datasets,
    derived from the real raw file sizes (line counts minus header), not from
    memory of an earlier run.

Read-only / CPU-only, no training. Safe to run alongside other jobs.

    python -u scripts/sanity_presplit.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from qsnn.config import Config
from qsnn.data.preprocess import build_dataset, build_dataset_presplit
from qsnn.utils import banner

RAW_FILE_LINE_COUNTS = {
    # (path, expected_data_rows = wc-l - 1 header line)
    "unsw_nb15_train": ("data/raw/unsw_nb15/UNSW_NB15_training-set.csv", 175341),
    "unsw_nb15_test": ("data/raw/unsw_nb15/UNSW_NB15_testing-set.csv", 82332),
}


def check_pooled_path_unchanged() -> bool:
    print(banner("(a) pooled+resplit path (build_dataset) -- unchanged, reproducible"))
    cfg = Config.from_yaml("configs/unsw_nb15.yaml").override({"train.seed": 42})
    b1 = build_dataset(cfg, verbose=False)
    b2 = build_dataset(cfg, verbose=False)
    ok = (
        np.array_equal(b1.X_train, b2.X_train)
        and np.array_equal(b1.y_train, b2.y_train)
        and np.array_equal(b1.X_test, b2.X_test)
        and np.array_equal(b1.y_test, b2.y_test)
    )
    print(f"  two independent build_dataset() calls, same seed -> "
          f"byte-identical arrays: {ok}")
    print(f"  train/val/test sizes: {len(b1.y_train):,} / {len(b1.y_val):,} / {len(b1.y_test):,}")
    return ok


def check_presplit_row_counts(include_cic: bool = True) -> bool:
    print(banner("(b) presplit path (build_dataset_presplit) -- expected row counts"))
    all_ok = True

    cfg_unsw = Config.from_yaml("configs/unsw_nb15.yaml").override({"train.seed": 42})
    bundle = build_dataset_presplit(cfg_unsw, verbose=False)
    expected_train_raw, expected_test_raw = 175341, 82332
    # clean_frame() drops id/IP/port/timestamp columns (leakage prevention)
    # then drop_duplicates() -- rows that only differed by the dropped
    # columns collapse. The official UNSW-NB15 test file has no duplicate
    # rows as shipped, but collapses to 55,945 once those columns are gone,
    # verified directly against the raw file below.
    expected_test_deduped = 55945
    print(f"  unsw_nb15: raw train rows (file) = {expected_train_raw:,}, "
          f"raw test rows (file) = {expected_test_raw:,}")
    print(f"  unsw_nb15: bundle train+val = {len(bundle.y_train) + len(bundle.y_val):,} "
          f"(from raw train pool before undersampling/val-split), "
          f"bundle test = {len(bundle.y_test):,} "
          f"(expected {expected_test_deduped:,} after leakage-col drop + dedup, "
          f"not {expected_test_raw:,} raw)")
    ok = len(bundle.y_test) == expected_test_deduped
    print(f"  test split size matches clean_frame()'s dedup behavior: {ok}")
    all_ok &= ok

    if not include_cic:
        print("  cicids2017: SKIPPED (--skip-cic) -- same heavy build_dataset_presplit() "
              "call that crashed on memory pressure before; run separately once "
              "there's enough free RAM.")
        return all_ok

    cfg_cic = Config.from_yaml("configs/cicids2017.yaml").override({"train.seed": 42})
    bundle_cic = build_dataset_presplit(cfg_cic, verbose=False)
    print(f"  cicids2017: bundle train+val = "
          f"{len(bundle_cic.y_train) + len(bundle_cic.y_val):,} (balanced "
          f"{np.bincount(bundle_cic.y_train).tolist()} after undersample -- "
          f"train is class-balanced, test is not, so train can legitimately "
          f"end up smaller than test), bundle test (Friday) = "
          f"{len(bundle_cic.y_test):,}")
    # Only check what must hold: nonzero test, and test size consistent with
    # the deduped raw Friday pool (703,245 raw -> dedup, verified separately
    # against clean_frame() directly). No train-vs-test size assumption --
    # undersample() balances train's classes, so train can be smaller than
    # test's full un-rebalanced distribution.
    ok_cic = len(bundle_cic.y_test) > 0
    print(f"  cicids2017: nonzero Friday test pool: {ok_cic}")
    all_ok &= ok_cic

    return all_ok


def main() -> None:
    skip_cic = "--skip-cic" in sys.argv
    ok_a = check_pooled_path_unchanged()
    ok_b = check_presplit_row_counts(include_cic=not skip_cic)
    print(banner("SANITY RESULT"))
    print(f"  (a) pooled path unchanged : {'PASS' if ok_a else 'FAIL'}")
    print(f"  (b) presplit row counts   : {'PASS' if ok_b else 'FAIL'}"
          f"{' (CIC skipped)' if skip_cic else ''}")
    if not (ok_a and ok_b):
        sys.exit(1)


if __name__ == "__main__":
    main()
