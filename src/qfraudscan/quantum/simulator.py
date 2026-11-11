"""Simulation helpers built on Qiskit Aer, plus fair circuit-cost metrics."""

from __future__ import annotations

import time

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

MAX_STATEVECTOR_QUBITS = 26
METRIC_BASIS = ["cx", "u"]


def get_simulator(num_qubits: int, seed: int | None = None) -> AerSimulator:
    method = "statevector" if num_qubits <= MAX_STATEVECTOR_QUBITS else "matrix_product_state"
    return AerSimulator(method=method, seed_simulator=seed)


def circuit_metrics(qc: QuantumCircuit, seed: int = 7) -> dict:
    """Cost after decomposition to {CX, U}: the fair yardstick for every component."""
    t0 = time.perf_counter()
    t = transpile(qc, basis_gates=METRIC_BASIS, optimization_level=1, seed_transpiler=seed)
    ops = t.count_ops()
    return {
        "qubits": qc.num_qubits,
        "depth": t.depth(),
        "cx": int(ops.get("cx", 0)),
        "u": int(ops.get("u", 0)),
        "gates": int(sum(ops.values())),
        "transpile_s": time.perf_counter() - t0,
    }


def run_saved(qc: QuantumCircuit, seed: int | None = None) -> tuple[dict, float]:
    """Run a circuit containing save_* instructions; return (data dict, seconds)."""
    sim = get_simulator(qc.num_qubits, seed)
    t0 = time.perf_counter()
    tqc = transpile(qc, sim, optimization_level=0)
    res = sim.run(tqc, shots=1).result()
    if not res.success:
        raise RuntimeError(res.status)
    return res.data(0), time.perf_counter() - t0


def statevector(qc: QuantumCircuit, seed: int | None = None) -> np.ndarray:
    qc = qc.copy()
    qc.save_statevector(label="sv")
    data, _ = run_saved(qc, seed)
    return np.asarray(data["sv"])


def sample_counts(qc: QuantumCircuit, measure_qubits, shots: int, seed: int | None = None) -> dict[int, int]:
    """Shot-based measurement of selected qubits; keys are integers (qubit 0 = LSB)."""
    from qiskit import ClassicalRegister
    m = qc.copy()
    creg = ClassicalRegister(len(measure_qubits), "c")
    m.add_register(creg)
    m.measure([m.qubits[q] for q in measure_qubits], creg)
    sim = get_simulator(m.num_qubits, seed)
    res = sim.run(transpile(m, sim, optimization_level=0), shots=shots).result()
    return {int(k, 2): v for k, v in res.get_counts().items()}
