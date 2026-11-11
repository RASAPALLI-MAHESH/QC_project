import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister

from qfraudscan.quantum.qrom import qrom_load
from helpers import basis_output


@pytest.mark.parametrize("n,b,seed", [(2, 2, 0), (3, 3, 1), (4, 4, 2), (3, 1, 3)])
def test_qrom_loads_every_entry_and_cleans_flag(n, b, seed):
    rng = np.random.default_rng(seed)
    table = rng.integers(0, 2 ** b, size=2 ** n)
    idx, data, flag = QuantumRegister(n, "i"), QuantumRegister(b, "d"), QuantumRegister(1, "q")
    qc = QuantumCircuit(idx, data, flag)
    qrom_load(qc, list(idx), list(data), table, flag[0])
    for x in range(2 ** n):
        out = basis_output(qc, x)
        assert out & (2 ** n - 1) == x
        assert (out >> n) & (2 ** b - 1) == table[x]
        assert out >> (n + b) == 0


def test_qrom_twice_is_identity():
    n, b = 3, 3
    table = [5, 0, 7, 1, 2, 6, 3, 4]
    idx, data, flag = QuantumRegister(n), QuantumRegister(b), QuantumRegister(1)
    qc = QuantumCircuit(idx, data, flag)
    qrom_load(qc, list(idx), list(data), table, flag[0])
    qrom_load(qc, list(idx), list(data), table, flag[0])
    for x in range(2 ** n):
        assert basis_output(qc, x) == x


def test_qrom_rejects_bad_table():
    qc = QuantumCircuit(QuantumRegister(2), QuantumRegister(1))
    with pytest.raises(ValueError):
        qrom_load(qc, qc.qubits[:2], qc.qubits[2:], [0, 1, 2, 0])
