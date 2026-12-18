#!/usr/bin/env python3
"""R2#7 gradient-attenuation diagnostic: 5 epochs, UNSW seed 42, QSNN only.

Logs per-named-parameter gradient norms every step (right after
loss.backward(), before grad_clip/opt.step()) via qsnn.engine.train's new
optional grad_log_path parameter -- additive, zero behavior change for every
other caller (default None).

Question: does the quantum-circuit gradient (qlif_layers.*.qweights) stay
comparable in magnitude to the classical parameters' gradients
(synapses.*.weight/.bias, qlif_layers.*.beta_logit/.thr_logit), or does it
shrink relative to them as training progresses?

Per-epoch checkpointing via the existing resume_path mechanism.

    python -u scripts/grad_attenuation_diagnostic.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qsnn.config import Config
from qsnn.data.preprocess import build_dataset
from qsnn.engine import full_evaluation, make_loaders, set_seed, train
from qsnn.models.qsnn import build_model
from qsnn.utils import banner, save_json

CONFIG_PATH = "configs/unsw_nb15.yaml"
SEED = 42
EPOCHS = 5
RUN_NAME = f"grad_attenuation_unsw_nb15_qsnn_seed{SEED}"
ARTIFACT_DIR = "artifacts/grad_attenuation"
GRAD_LOG_PATH = "results/revision/grad_attenuation/grad_norms.csv"


def main() -> None:
    print(banner(f"GRADIENT-ATTENUATION DIAGNOSTIC: unsw_nb15 seed={SEED} "
                 f"epochs={EPOCHS} (R2#7 investigation)"), flush=True)

    cfg = Config.from_yaml(CONFIG_PATH).override({
        "train.seed": SEED, "data.seed": SEED,
        "train.run_name": RUN_NAME, "train.out_dir": ARTIFACT_DIR,
        "train.epochs": EPOCHS,
    })
    set_seed(SEED)

    resume_path = os.path.join(ARTIFACT_DIR, RUN_NAME, "last.pt")
    if os.path.exists(resume_path):
        print(f"[resume] found {resume_path}", flush=True)
    else:
        print(f"[start] unsw_nb15 seed={SEED} epochs={EPOCHS}", flush=True)

    bundle = build_dataset(cfg, verbose=False)
    cfg.model.n_classes = bundle.n_classes
    model = build_model(cfg, bundle.n_features)
    loaders = make_loaders(bundle, cfg)

    model, hist = train(model, loaders, cfg, bundle.class_weights, bundle.n_classes,
                        resume_path=resume_path, grad_log_path=GRAD_LOG_PATH)
    res = full_evaluation(model, loaders, cfg, bundle)
    m = res["detection"]

    out_dir = os.path.join(ARTIFACT_DIR, RUN_NAME)
    os.makedirs(out_dir, exist_ok=True)
    save_json({"config": cfg.to_dict(), "result": res}, os.path.join(out_dir, "results.json"))

    print(f"[done] unsw_nb15 seed={SEED} f1={m.get('f1'):.4f} fpr={m.get('fpr'):.4f} "
          f"-> {GRAD_LOG_PATH}", flush=True)
    print(banner("GRADIENT-ATTENUATION DIAGNOSTIC COMPLETE"), flush=True)


if __name__ == "__main__":
    main()
