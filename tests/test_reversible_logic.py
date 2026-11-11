import pytest
from qiskit import QuantumCircuit, QuantumRegister

from qfraudscan.quantum.reversible_logic import equals_const, greater_than_const
from helpers import basis_output


def _layout(b):
    x, f, a = QuantumRegister(b, "x"), QuantumRegister(1, "f"), QuantumRegister(max(b - 1, 1), "a")
    return QuantumCircuit(x, f, a), x, f[0], list(a)


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_greater_than_const_exhaustive(b):
    for c in range(-1, 2 ** b + 1):
        qc, x, flag, anc = _layout(b)
        greater_than_const(qc, list(x), c, flag, anc)
        for v in range(2 ** b):
            out = basis_output(qc, v)
            assert out & (2 ** b - 1) == v, "input register changed"
            assert (out >> b) & 1 == int(v > c), f"b={b} c={c} v={v}"
            assert out >> (b + 1) == 0, "comparator ancillas not clean"


@pytest.mark.parametrize("b", [1, 2, 3])
def test_equals_const_exhaustive(b):
    for c in range(2 ** b):
        qc, x, flag, anc = _layout(b)
        equals_const(qc, list(x), c, flag)
        for v in range(2 ** b):
            out = basis_output(qc, v)
            assert (out >> b) & 1 == int(v == c)
            assert out & (2 ** b - 1) == v
