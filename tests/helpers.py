"""Test helpers: exact basis-state and superposition checks via Aer."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from qfraudscan.quantum.simulator import statevector


_CLASSICAL = {"x", "cx", "ccx", "mcx"}


def basis_output(circuit: QuantumCircuit, in_index: int) -> int:
    """Run a classical-reversible circuit on |in_index> and return the output basis index.

    X/CX/CCX/MCX-only circuits use a fast bit-level simulation; anything else
    falls back to an Aer statevector run.
    """
    if all(inst.operation.name in _CLASSICAL for inst in circuit.data):
        state = in_index
        for inst in circuit.data:
            qs = [circuit.find_bit(q).index for q in inst.qubits]
            *controls, target = qs
            if all(state >> c & 1 for c in controls):
                state ^= 1 << target
        return state
    qc = circuit.copy_empty_like()
    for i in range(qc.num_qubits):
        if in_index >> i & 1:
            qc.x(i)
    qc.compose(circuit, inplace=True)
    sv = statevector(qc)
    out = int(np.argmax(np.abs(sv)))
    assert np.isclose(abs(sv[out]), 1.0, atol=1e-8), "circuit is not a basis permutation"
    return out


def oracle_matches(oracle, truth: np.ndarray, exclude=()) -> bool:
    """Exact check: oracle on uniform-index ⊗ |0..0> == Σ (-1)^{f(x)} |x>|0..0> / √N.

    Every amplitude is compared (global phase included), so this verifies the
    phase pattern and that every ancilla is returned to |0>, in one shot.
    """
    n, N = oracle.n_index, oracle.N
    qc = oracle.empty()
    qc.h(qc.qubits[:n])
    qc.compose(oracle.build(exclude), inplace=True)
    sv = statevector(qc)
    expected = np.zeros(2 ** oracle.num_qubits, dtype=complex)
    signs = np.where(np.asarray(truth, dtype=bool), -1.0, 1.0)
    for x in exclude:
        signs[x] *= -1
    expected[:N] = signs / np.sqrt(N)
    return bool(np.allclose(sv, expected, atol=1e-8))
