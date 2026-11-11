"""Exact oracle verification against an independent classical reference.

The check prepares ``H^n|0>`` on the index register (all ancillas at |0>),
applies the oracle once and compares *every* amplitude with
``Σ_x (-1)^{f(x)} |x>|0..0> / √N``. One statevector run therefore confirms both
the phase pattern and that every ancilla is returned to |0>.

The reference truth vector comes from the classical predicate. It is used
here only to validate the circuit, never to build it.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .simulator import statevector

MAX_VERIFY_QUBITS = 24


def verify_oracle(oracle, truth, exclude: Iterable[int] = (), seed: int | None = None,
                  max_qubits: int = MAX_VERIFY_QUBITS) -> dict:
    """Return ``{"checked", "matches", "phase_mismatches", "ancilla_leak", "max_error"}``.

    ``phase_mismatches`` lists the indices whose sign differs from the
    reference. ``ancilla_leak`` is the probability mass found outside the
    ancillas-at-zero subspace (0 for a correct, clean oracle).
    """
    n, N = oracle.n_index, oracle.N
    if oracle.num_qubits > max_qubits:
        return {"checked": False, "reason": f"{oracle.num_qubits} qubits > {max_qubits}",
                "matches": None}
    exclude = list(exclude)
    qc = oracle.empty()
    qc.h(qc.qubits[:n])
    qc.compose(oracle.build(exclude), inplace=True)
    sv = statevector(qc, seed)

    signs = np.where(np.asarray(truth, dtype=bool), -1.0, 1.0)
    for x in exclude:
        signs[x] *= -1
    expected = np.zeros_like(sv)
    expected[:N] = signs / np.sqrt(N)

    leak = float(np.sum(np.abs(sv[N:]) ** 2))
    got_signs = np.sign(np.real(sv[:N]))
    mismatches = [int(x) for x in np.flatnonzero(got_signs != signs)]
    max_err = float(np.max(np.abs(sv - expected)))
    return {"checked": True, "matches": bool(max_err < 1e-8), "phase_mismatches": mismatches,
            "ancilla_leak": leak, "max_error": max_err, "qubits": oracle.num_qubits}
