"""Lookup-table QROM: |x>|0> -> |x>|D[x]>.

For every index ``x`` with a non-zero entry:

* if ``D[x]`` has a single set bit, one n-controlled X writes it directly;
* otherwise a flag qubit is set by an n-controlled X on ``idx == x``, CNOTs
  fan that flag out to the set data bits, and the flag is cleared again.

Entries are visited in Gray-code order, so the X gates that select the
control pattern change only one index bit between neighbours.

Cost is O(N) multi-controlled gates per load. Building the circuit means
reading every record (O(N) classical work), which is the data-loading
bottleneck the benchmark reports.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Qubit


def qrom_load(qc: QuantumCircuit, index: Sequence[Qubit], data: Sequence[Qubit],
              table: Sequence[int], flag: Qubit | None = None):
    n = len(index)
    N = 2 ** n
    table = np.asarray(table, dtype=int)
    if len(table) != N:
        raise ValueError(f"table has {len(table)} entries, index register addresses {N}")
    if table.min(initial=0) < 0 or table.max(initial=0) >= 2 ** len(data):
        raise ValueError("table values do not fit in the data register")

    applied = 0  # bit i set -> X currently applied on index[i]
    for g in range(N):
        x = g ^ (g >> 1)  # Gray-code order
        v = int(table[x])
        if v == 0:
            continue
        need = (~x) & (N - 1)  # X where the pattern bit is 0
        for i in range(n):
            if (applied ^ need) >> i & 1:
                qc.x(index[i])
        applied = need
        set_bits = [i for i in range(len(data)) if v >> i & 1]
        if len(set_bits) == 1 or flag is None:
            for i in set_bits:
                qc.mcx(list(index), data[i])
        else:
            qc.mcx(list(index), flag)
            for i in set_bits:
                qc.cx(flag, data[i])
            qc.mcx(list(index), flag)
    for i in range(n):
        if applied >> i & 1:
            qc.x(index[i])
