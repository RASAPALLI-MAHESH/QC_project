"""Reversible building blocks: constant comparators, equality tests and multi-controlled Z.

Registers are little-endian: ``bits[0]`` is the least-significant bit.

``x > c`` comparator
--------------------
``x > c`` holds exactly when ``x >= a`` with ``a = c + 1``, which is the
carry-out of ``x + s`` where ``s = 2**b - a``. Because ``s`` is a classical
constant, each carry step simplifies:

* ``s_i = 0``  ->  ``carry_{i+1} = x_i AND carry_i``   (one Toffoli)
* ``s_i = 1``  ->  ``carry_{i+1} = x_i OR  carry_i``   (Toffoli + X conjugation)

While the incoming carry is still the constant 0, a step is either a CNOT
copy or nothing at all. Intermediate carries go into ``b-1`` ancillas, the
carry-out goes into ``flag``, and the ancillas are then uncomputed. The
ancillas end clean, so every comparator in the oracle can share them.
"""

from __future__ import annotations

from typing import Sequence

from qiskit import QuantumCircuit
from qiskit.circuit import Qubit


def _x_conjugated(qc: QuantumCircuit, qubits: Sequence[Qubit], pattern: int):
    """Apply X to every qubit whose bit in ``pattern`` is 0, so that the
    'all ones' control state matches ``pattern``."""
    for i, q in enumerate(qubits):
        if not (pattern >> i) & 1:
            qc.x(q)


def mcz(qc: QuantumCircuit, qubits: Sequence[Qubit]):
    """Phase-flip the |11...1> state of ``qubits``."""
    qubits = list(qubits)
    if not qubits:
        qc.global_phase += 3.141592653589793
        return
    if len(qubits) == 1:
        qc.z(qubits[0])
        return
    target = qubits[-1]
    qc.h(target)
    qc.mcx(qubits[:-1], target)
    qc.h(target)


def mcz_on_pattern(qc: QuantumCircuit, qubits: Sequence[Qubit], pattern: int):
    """Phase-flip the computational basis state ``|pattern>`` of ``qubits``."""
    _x_conjugated(qc, qubits, pattern)
    mcz(qc, qubits)
    _x_conjugated(qc, qubits, pattern)


def equals_const(qc: QuantumCircuit, bits: Sequence[Qubit], const: int, flag: Qubit):
    """flag ^= (x == const)."""
    _x_conjugated(qc, bits, const)
    qc.mcx(list(bits), flag)
    _x_conjugated(qc, bits, const)


def _carry_steps(bits: Sequence[Qubit], s: int, ancillas: Sequence[Qubit], flag: Qubit):
    """Yield (op, args) steps computing the carry chain; the last step writes ``flag``."""
    b = len(bits)
    carry: Qubit | None = None  # None == constant 0
    steps = []
    for i in range(b):
        target = flag if i == b - 1 else ancillas[i]
        s_i = (s >> i) & 1
        if carry is None:
            if s_i:
                steps.append(("copy", bits[i], target))
                carry = target
            # s_i == 0 with zero carry: next carry stays constant 0
        else:
            steps.append(("or" if s_i else "and", bits[i], carry, target))
            carry = target
    return steps


def _apply_step(qc: QuantumCircuit, step):
    kind = step[0]
    if kind == "copy":
        qc.cx(step[1], step[2])
    elif kind == "and":
        qc.ccx(step[1], step[2], step[3])
    elif kind == "or":
        x, c, t = step[1:]
        qc.x(x); qc.x(c)
        qc.ccx(x, c, t)
        qc.x(t)
        qc.x(x); qc.x(c)


def greater_than_const(qc: QuantumCircuit, bits: Sequence[Qubit], const: int,
                       flag: Qubit, ancillas: Sequence[Qubit]):
    """flag ^= (x > const) for unsigned ``x`` on ``bits``; ancillas start and end at |0>."""
    b = len(bits)
    cap = 2 ** b - 1
    if const < 0:
        qc.x(flag)
        return
    if const >= cap:
        return
    if len(ancillas) < b - 1:
        raise ValueError(f"comparator on {b} bits needs {b - 1} ancillas, got {len(ancillas)}")
    s = 2 ** b - (const + 1)
    steps = _carry_steps(bits, s, ancillas, flag)
    # A step targeting the flag is always last (the top bit always writes the flag
    # once a non-zero carry exists, because s >= 1 means some s_i = 1 at or below the top).
    body, final = steps[:-1], steps[-1]
    for st in body:
        _apply_step(qc, st)
    _apply_step(qc, final)
    for st in reversed(body):  # each step is self-inverse
        _apply_step(qc, st)
