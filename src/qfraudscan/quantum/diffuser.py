"""Grover diffusion operator D = 2|s><s| - I on the index register (with the exact global phase)."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from .reversible_logic import mcz_on_pattern


def append_diffuser(qc: QuantumCircuit, index_qubits) -> QuantumCircuit:
    """H^n (I - 2|0><0|) H^n = I - 2|s><s|; a global phase of pi makes it 2|s><s| - I.

    The global phase is irrelevant for plain Grover but matters once the
    operator is controlled (quantum counting).
    """
    idx = [qc.qubits[i] if isinstance(i, int) else i for i in index_qubits]
    qc.h(idx)
    mcz_on_pattern(qc, idx, 0)
    qc.h(idx)
    qc.global_phase += np.pi
    return qc


def diffuser_circuit(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name="diffuser")
    return append_diffuser(qc, range(n))
