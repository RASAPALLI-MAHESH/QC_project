"""Phase oracles  U_f |x>|0..0> = (-1)^{f(x)} |x>|0..0>.

Three oracles share one interface:

* ``IndexListOracle``: Stage 1, a controlled prototype. The marked set is
  stated explicitly as index patterns (the textbook Grover oracle). It does
  not read any transaction data.
* ``FeatureRuleOracle``: Stages 2 and 3. It evaluates a quantized DNF
  ``Rule`` (a hand rule or a compiled decision tree) coherently from
  transaction features loaded by QROM.

FeatureRuleOracle layout (qubit 0 is the LSB of the index, so the index
register always comes first):

    idx[n] | data[b_max] | cond flags | cmp ancillas | qrom flag | term flags

Streaming compute section ``C``: for each feature, QROM-load it into the
shared data register, write each comparator result into its own condition
flag, then QROM-unload. The data register therefore needs only the width of
the *widest* feature, not the sum of all feature widths. The phase section
``P`` applies Z/MCZ over the literal flags; for exclusive terms, the term
phases multiply into (-1)^{OR}. Finally ``C^-1`` restores every ancilla to
|0>. The predicate is never evaluated classically while the oracle is built:
the builder only *reads the data table*, exactly as a QROM must.

``exclude`` adds one X-conjugated MCZ per already-found index. That index
is marked, so flipping its phase again un-marks it. ``find_all`` uses this.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister

from ..classical.fraud_rules import Condition, Rule
from .qrom import qrom_load
from .reversible_logic import equals_const, greater_than_const, mcz, mcz_on_pattern

TRUE, FALSE = "TRUE", "FALSE"


@dataclass(frozen=True)
class CanonCond:
    feature: str
    kind: str  # 'gt' | 'eq'
    const: int


def normalize_condition(c: Condition, bits: int):
    """Map a quantized Condition to (CanonCond, positive) or TRUE/FALSE."""
    v = c.value
    if v != int(v):
        raise ValueError(f"{c}: quantized conditions need integer thresholds")
    v = int(v)
    cap = 2 ** bits - 1
    kind, const, positive = {
        ">": ("gt", v, True), "<=": ("gt", v, False),
        ">=": ("gt", v - 1, True), "<": ("gt", v - 1, False),
        "==": ("eq", v, True), "!=": ("eq", v, False),
    }[c.op]
    if kind == "gt":
        if const < 0:
            return TRUE if positive else FALSE
        if const >= cap:
            return FALSE if positive else TRUE
    else:
        if const < 0 or const > cap:
            return FALSE if positive else TRUE
    return CanonCond(c.feature, kind, const), positive


@dataclass
class OracleBase:
    n_index: int
    circuit_template: QuantumCircuit = field(init=False, repr=False)

    @property
    def N(self) -> int:
        return 2 ** self.n_index

    @property
    def num_qubits(self) -> int:
        return self.circuit_template.num_qubits

    @property
    def index_qubits(self) -> list[int]:
        return list(range(self.n_index))

    def empty(self) -> QuantumCircuit:
        return self.circuit_template.copy_empty_like()

    def _append_exclusions(self, qc: QuantumCircuit, exclude: Iterable[int]):
        idx = qc.qubits[: self.n_index]
        for x in sorted(set(int(e) for e in exclude)):
            mcz_on_pattern(qc, idx, x)

    def build(self, exclude: Iterable[int] = ()) -> QuantumCircuit:
        raise NotImplementedError

    def components(self) -> dict[str, tuple[QuantumCircuit, int]]:
        """{name: (sub-circuit, times applied per oracle call)} for cost breakdowns."""
        raise NotImplementedError

    @property
    def ancilla_count(self) -> int:
        return self.num_qubits - self.n_index


class IndexListOracle(OracleBase):
    """Stage 1: phase-flip an explicitly given set of index patterns."""

    def __init__(self, n_index: int, marked: Iterable[int]):
        super().__init__(n_index)
        self.marked = sorted(set(int(m) for m in marked))
        if any(not 0 <= m < 2 ** n_index for m in self.marked):
            raise ValueError("marked index out of range")
        self.circuit_template = QuantumCircuit(QuantumRegister(n_index, "idx"))

    def _phase(self) -> QuantumCircuit:
        qc = self.empty()
        for m in self.marked:
            mcz_on_pattern(qc, qc.qubits, m)
        return qc

    def build(self, exclude: Iterable[int] = ()) -> QuantumCircuit:
        qc = self._phase()
        self._append_exclusions(qc, exclude)
        qc.name = "oracle"
        return qc

    def components(self):
        return {"phase": (self._phase(), 1)}


class FeatureRuleOracle(OracleBase):
    """Stages 2/3: coherent evaluation of a quantized DNF rule over QROM-loaded features."""

    def __init__(self, n_index: int, feature_tables: dict[str, Sequence[int]],
                 feature_bits: dict[str, int], rule: Rule):
        super().__init__(n_index)
        self.rule = rule
        self.feature_bits = dict(feature_bits)
        N = 2 ** n_index

        # --- normalise the rule into literal terms ----------------------------------
        conds: dict[CanonCond, int] = {}
        terms: list[list[tuple[int, bool]]] = []
        always_true = False
        for term in rule.terms:
            lits: dict[int, bool] = {}
            dead = False
            for c in term:
                if c.feature not in self.feature_bits:
                    raise ValueError(f"feature {c.feature!r} has no bit width")
                norm = normalize_condition(c, self.feature_bits[c.feature])
                if norm == TRUE:
                    continue
                if norm == FALSE:
                    dead = True
                    break
                cc, pos = norm
                cid = conds.setdefault(cc, len(conds))
                if lits.get(cid, pos) != pos:  # x AND NOT x
                    dead = True
                    break
                lits[cid] = pos
            if dead:
                continue
            if not lits:
                always_true = True
            terms.append(sorted(lits.items()))
        self.conditions = list(conds)
        self.terms = terms
        self.always_true = always_true
        self.exclusive = rule.exclusive or len(terms) <= 1

        used = sorted({cc.feature for cc in self.conditions}, key=list(feature_bits).index)
        self.used_features = used
        self.tables = {}
        for f in used:
            t = np.asarray(feature_tables[f], dtype=int)
            if len(t) != N:
                raise ValueError(f"table for {f!r} has {len(t)} rows, expected {N}")
            self.tables[f] = t

        # --- registers --------------------------------------------------------------
        b_max = max((self.feature_bits[f] for f in used), default=0)
        gt_bits = [self.feature_bits[cc.feature] for cc in self.conditions if cc.kind == "gt"]
        regs = [QuantumRegister(n_index, "idx")]
        if b_max:
            regs.append(QuantumRegister(b_max, "data"))
        if self.conditions:
            regs.append(QuantumRegister(len(self.conditions), "cond"))
        n_cmp = max(gt_bits, default=1) - 1
        if n_cmp > 0:
            regs.append(QuantumRegister(n_cmp, "cmp"))
        needs_qflag = any(bin(int(v)).count("1") > 1 for t in self.tables.values() for v in t)
        if needs_qflag:
            regs.append(QuantumRegister(1, "qflag"))
        self.needs_term_flags = (not self.exclusive) and len(terms) > 1 and not always_true
        if self.needs_term_flags:
            regs.append(QuantumRegister(len(terms), "term"))
        self.circuit_template = QuantumCircuit(*regs)
        self._regs = {r.name: r for r in regs}

    # --- sections -------------------------------------------------------------------
    def _reg(self, name):
        return self._regs.get(name, [])

    def _qrom(self, qc, f):
        data = list(self._reg("data"))[: self.feature_bits[f]]
        flag = self._reg("qflag")[0] if self._reg("qflag") else None
        qrom_load(qc, self._reg("idx"), data, self.tables[f], flag)

    def _compute(self, qrom=True, cmp=True) -> QuantumCircuit:
        """C: stream every feature through the data register and set the condition flags."""
        qc = self.empty()
        data = list(self._reg("data"))
        for f in self.used_features:
            if qrom:
                self._qrom(qc, f)
            if cmp:
                bits = data[: self.feature_bits[f]]
                for cid, cc in enumerate(self.conditions):
                    if cc.feature != f:
                        continue
                    flag = self._reg("cond")[cid]
                    if cc.kind == "gt":
                        greater_than_const(qc, bits, cc.const, flag, list(self._reg("cmp")))
                    else:
                        equals_const(qc, bits, cc.const, flag)
            if qrom:
                self._qrom(qc, f)  # the lookup table is self-inverse: this unloads
        return qc

    def _term_literals(self, term):
        cond = self._reg("cond")
        return [(cond[cid], pos) for cid, pos in term]

    def _phase(self) -> QuantumCircuit:
        qc = self.empty()
        if self.always_true:
            qc.global_phase += np.pi
            return qc
        if not self.terms:
            return qc
        if not self.needs_term_flags:
            for term in self.terms:
                lits = self._term_literals(term)
                pattern = sum(1 << i for i, (_, pos) in enumerate(lits) if pos)
                mcz_on_pattern(qc, [q for q, _ in lits], pattern)
            return qc
        # Non-exclusive OR: T_i = AND(literals); phase -1 unless all T_i = 0.
        tflags = list(self._reg("term"))
        and_part = self.empty()
        for t, term in zip(tflags, self.terms):
            lits = self._term_literals(term)
            for q, pos in lits:
                if not pos:
                    and_part.x(q)
            and_part.mcx([q for q, _ in lits], t)
            for q, pos in lits:
                if not pos:
                    and_part.x(q)
        qc.compose(and_part, inplace=True)
        mcz_on_pattern(qc, tflags, 0)
        qc.global_phase += np.pi
        qc.compose(and_part.inverse(), inplace=True)
        return qc

    def build(self, exclude: Iterable[int] = ()) -> QuantumCircuit:
        compute = self._compute()
        qc = self.empty()
        qc.compose(compute, inplace=True)
        qc.compose(self._phase(), inplace=True)
        self._append_exclusions(qc, exclude)
        qc.compose(compute.inverse(), inplace=True)
        qc.name = "oracle"
        return qc

    def components(self):
        return {
            "qrom": (self._compute(qrom=True, cmp=False), 2),
            "comparators": (self._compute(qrom=False, cmp=True), 2),
            "phase": (self._phase(), 1),
        }

    def describe(self) -> dict:
        regs = {name: len(r) for name, r in self._regs.items()}
        return {"rule": str(self.rule), "terms": len(self.terms), "conditions": len(self.conditions),
                "exclusive": self.exclusive, "registers": regs, "qubits": self.num_qubits}
