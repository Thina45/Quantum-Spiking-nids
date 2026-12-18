"""Multiprocessing worker for noisy-model inference chunks. Module-level
(not inline) because `spawn` requires a picklable, importable target.

Each worker rebuilds the model locally from a config dict + state_dict (not
sharing a live PennyLane device/model object across the process boundary --
those aren't safely shareable) and sets torch's intra-op thread count BEFORE
building anything, to avoid 4-8 workers each grabbing ~8 BLAS threads and
oversubscribing the same physical cores.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_chunk(args):
    """args: (chunk_X, config_path, state_dict, n_classes, n_features, noise_p,
    damping_ratio, num_threads, chunk_id). Returns (chunk_id, probs_numpy)."""
    chunk_X, config_path, state_dict, n_classes, n_features, noise_p, damping_ratio, num_threads, chunk_id = args

    import torch
    torch.set_num_threads(num_threads)
    print(f"[worker chunk={chunk_id}] torch.get_num_threads()={torch.get_num_threads()}", flush=True)

    from qsnn.config import Config
    from qsnn.models.qsnn import build_model

    cfg = Config.from_yaml(config_path)
    cfg.model.n_classes = n_classes
    cfg.noise.enabled = noise_p > 0
    cfg.noise.backend = "analytic"
    cfg.noise.depolarizing = noise_p
    cfg.noise.amplitude_damping = noise_p * damping_ratio
    cfg.noise.shots = None

    model = build_model(cfg, n_features)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    with torch.no_grad():
        xb = torch.as_tensor(chunk_X, dtype=torch.float32)
        probs = torch.softmax(model(xb), dim=-1).numpy()
    return chunk_id, probs
