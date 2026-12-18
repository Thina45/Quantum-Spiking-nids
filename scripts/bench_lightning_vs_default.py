#!/usr/bin/env python3
"""Isolated benchmark: default.qubit vs lightning.qubit, same QLIF circuit.

Read-only diagnostic. Does NOT touch the running Priority 8 processes (does
not import or modify anything they're using beyond reading the same module
file; runs as its own separate process with its own thread settings).

    python -u scripts/bench_lightning_vs_default.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pennylane as qml
import torch

from qsnn.models.qlif import QuantumLIFLayer

N_QUBITS = 8          # matches configs/unsw_nb15.yaml data.n_features / model.n_qubits
ANSATZ_LAYERS = 2
BATCH_SIZE = 256      # matches configs/*.yaml train.batch_size
N_BATCHES = 200
SEED = 42


def make_layer(device_name: str) -> QuantumLIFLayer:
    # lightning.qubit does not support diff_method="backprop" with the torch
    # interface -- it needs "adjoint" instead. This is itself a real finding:
    # switching backends for training would also mean switching the gradient
    # method, not just swapping qml.device(...). Forward-pass timing (what
    # this benchmark measures) is unaffected by diff_method.
    diff_method = "backprop" if device_name == "default.qubit" else "adjoint"
    layer = QuantumLIFLayer(
        n_qubits=N_QUBITS, ansatz_layers=ANSATZ_LAYERS, ansatz="strong",
        diff_method=diff_method, noise=None, seed=1234,
    )
    # swap the device in place, same wires/shots, rebuild the qnode on it
    layer.dev = qml.device(device_name, wires=N_QUBITS, shots=None)
    layer.diff_method = diff_method

    wires = list(range(N_QUBITS))
    noise_op = layer._noise_op

    @qml.qnode(layer.dev, interface="torch", diff_method=layer.diff_method)
    def circuit(inputs, weights):
        for i in wires:
            qml.RY(inputs[..., i], wires=i)
        noise_op(wires)
        from qsnn.models.qlif import _ansatz
        _ansatz(weights, wires, layer.ansatz)
        noise_op(wires)
        return [qml.expval(qml.PauliZ(i)) for i in wires]

    layer.circuit = circuit
    return layer


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    theta = torch.rand(BATCH_SIZE, N_QUBITS) * np.pi  # same bounded range as membrane_to_angle output

    print(f"n_qubits={N_QUBITS}  ansatz_layers={ANSATZ_LAYERS}  "
          f"batch_size={BATCH_SIZE}  n_batches={N_BATCHES}")

    layer_default = make_layer("default.qubit")
    layer_lightning = make_layer("lightning.qubit")
    # use the SAME trained weights for both so outputs are directly comparable
    layer_lightning.qweights.data.copy_(layer_default.qweights.data)

    # -- correctness check: single batch, compare outputs numerically --------
    with torch.no_grad():
        out_default = layer_default._p_excited(theta)
        out_lightning = layer_lightning._p_excited(theta)
    max_abs_diff = (out_default - out_lightning).abs().max().item()
    allclose = torch.allclose(out_default, out_lightning, atol=1e-6, rtol=1e-5)
    print(f"\n[correctness] max abs diff = {max_abs_diff:.3e}  "
          f"allclose(atol=1e-6, rtol=1e-5) = {allclose}")

    # -- timing: default.qubit -------------------------------------------
    with torch.no_grad():
        layer_default._p_excited(theta)  # warmup
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(N_BATCHES):
            layer_default._p_excited(theta)
    t_default = time.perf_counter() - t0

    # -- timing: lightning.qubit -------------------------------------------
    with torch.no_grad():
        layer_lightning._p_excited(theta)  # warmup
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(N_BATCHES):
            layer_lightning._p_excited(theta)
    t_lightning = time.perf_counter() - t0

    print(f"\n[timing] default.qubit : {t_default:.2f}s total, "
          f"{1000*t_default/N_BATCHES:.2f} ms/batch")
    print(f"[timing] lightning.qubit: {t_lightning:.2f}s total, "
          f"{1000*t_lightning/N_BATCHES:.2f} ms/batch")
    print(f"[timing] speedup (default/lightning): {t_default/t_lightning:.2f}x")


if __name__ == "__main__":
    main()
