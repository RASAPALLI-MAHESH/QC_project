"""Multi-target Grover search: fixed-k runs, BBHT search for unknown M, find-all, and quantum counting.

Measurement model: the exact marginal distribution of the index register
after j Grover iterations is computed once per (exclusion set, j_max), in a
single Aer run with one ``save_probabilities`` per iteration. A "1-shot
measurement" is then a draw from that distribution. This is statistically
identical to rerunning the circuit with ``shots=1`` and much faster.
``sample_counts`` still runs real shot-based Aer measurements, for
histograms and demos.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile

from .diffuser import append_diffuser
from .oracle import OracleBase
from .simulator import get_simulator, run_saved, sample_counts


# ---------------------------------------------------------------- theory ------------
def theta(N: int, M: int) -> float:
    return math.asin(math.sqrt(M / N))


def theoretical_success(N: int, M: int, k: int) -> float:
    """P(measure a marked index) after k iterations = sin^2((2k+1)θ)."""
    if M == 0:
        return 0.0
    return math.sin((2 * k + 1) * theta(N, M)) ** 2


def optimal_iterations(N: int, M: int) -> int:
    """Integer k maximising the success probability (needs M, so for analysis only)."""
    if M == 0 or M >= N:
        return 0
    k_real = math.pi / (4 * theta(N, M)) - 0.5
    cands = {max(0, math.floor(k_real)), max(0, math.ceil(k_real))}
    return max(cands, key=lambda k: theoretical_success(N, M, k))


# ---------------------------------------------------------------- results ------------
@dataclass
class SearchResult:
    found: int | None
    oracle_calls: int
    verifications: int
    rounds: list = field(default_factory=list)  # (j, measured index, verified?)


@dataclass
class FindAllResult:
    found: list[int]
    oracle_calls: int
    verifications: int
    searches: list[SearchResult]
    sim_seconds: float


# ---------------------------------------------------------------- engine -------------
class GroverSearch:
    def __init__(self, oracle: OracleBase, seed: int | None = None):
        self.oracle = oracle
        self.seed = seed
        self.N = oracle.N
        self.n = oracle.n_index
        self._oracle_cache: dict[tuple, QuantumCircuit] = {}
        self._prob_cache: dict[tuple, np.ndarray] = {}
        self.sim_seconds = 0.0

    def oracle_circuit(self, exclude: Iterable[int] = ()) -> QuantumCircuit:
        key = tuple(sorted(set(exclude)))
        if key not in self._oracle_cache:
            self._oracle_cache[key] = self.oracle.build(key)
        return self._oracle_cache[key]

    def grover_circuit(self, k: int, exclude: Iterable[int] = (), save_each: bool = False) -> QuantumCircuit:
        oc = self.oracle_circuit(exclude)
        qc = self.oracle.empty()
        idx = qc.qubits[: self.n]
        qc.h(idx)
        if save_each:
            qc.save_probabilities(idx, label="p0")
        for j in range(1, k + 1):
            qc.compose(oc, inplace=True)
            append_diffuser(qc, idx)
            if save_each:
                qc.save_probabilities(idx, label=f"p{j}")
        return qc

    def iteration_probabilities(self, j_max: int, exclude: Iterable[int] = ()) -> np.ndarray:
        """Array P[j, x] = Pr(measure x after j iterations), j = 0..j_max (exact)."""
        key = tuple(sorted(set(exclude)))
        cached = self._prob_cache.get(key)
        if cached is not None and cached.shape[0] > j_max:
            return cached[: j_max + 1]
        qc = self.grover_circuit(j_max, key, save_each=True)
        data, secs = run_saved(qc, self.seed)
        self.sim_seconds += secs
        P = np.array([np.asarray(data[f"p{j}"], dtype=float) for j in range(j_max + 1)])
        self._prob_cache[key] = P
        return P

    def sample_counts(self, k: int, shots: int = 1024, exclude: Iterable[int] = ()) -> dict[int, int]:
        return sample_counts(self.grover_circuit(k, exclude), list(range(self.n)), shots, self.seed)

    # -- BBHT: Boyer, Brassard, Høyer, Tapp (1998), unknown number of solutions ----
    def bbht(self, verify: Callable[[int], int], rng: np.random.Generator,
             exclude: Iterable[int] = (), max_oracle_calls: int | None = None,
             lam: float = 6 / 5) -> SearchResult:
        exclude = tuple(sorted(set(exclude)))
        excl_set = set(exclude)
        if max_oracle_calls is None:
            max_oracle_calls = math.ceil(9 * math.sqrt(self.N))
        m_cap = math.sqrt(self.N)
        P = self.iteration_probabilities(math.ceil(m_cap), exclude)
        m, calls, ver, rounds = 1.0, 0, 0, []
        while calls <= max_oracle_calls and len(rounds) < 10 * max_oracle_calls + 100:
            j = int(rng.integers(0, math.ceil(m)))
            if calls + j > max_oracle_calls:
                break
            p = P[j] / P[j].sum()
            x = int(rng.choice(self.N, p=p))
            calls += j
            if x in excl_set:
                ok = False  # known duplicate; no classical query needed
            else:
                ver += 1
                ok = bool(verify(x))
            rounds.append((j, x, ok))
            if ok:
                return SearchResult(x, calls, ver, rounds)
            m = min(lam * m, m_cap)
        return SearchResult(None, calls, ver, rounds)

    def find_all(self, verify: Callable[[int], int], rng: np.random.Generator,
                 max_oracle_calls_factor: float = 9.0, max_targets: int | None = None) -> FindAllResult:
        """Repeat BBHT, un-marking each verified hit with the exclusion oracle.

        Stops when a BBHT run exhausts its budget (no remaining targets, with
        high probability) or after ``max_targets`` hits.
        """
        t0 = self.sim_seconds
        found: list[int] = []
        searches = []
        budget = math.ceil(max_oracle_calls_factor * math.sqrt(self.N))
        while len(found) < self.N and (max_targets is None or len(found) < max_targets):
            r = self.bbht(verify, rng, exclude=found, max_oracle_calls=budget)
            searches.append(r)
            if r.found is None:
                break
            found.append(r.found)
        return FindAllResult(found, sum(s.oracle_calls for s in searches),
                             sum(s.verifications for s in searches), searches, self.sim_seconds - t0)


# ---------------------------------------------------------------- quantum counting ---
def quantum_count(oracle: OracleBase, t: int = 5, shots: int = 2048, seed: int | None = None) -> dict:
    """Estimate M by phase estimation on G = D·O (eigenphases e^{±2iθ}, sin²θ = M/N).

    Applies 2^t - 1 controlled Grover iterations, so it is meant for small
    instances. Returns the most frequent estimate and the full distribution.
    """
    n, N = oracle.n_index, oracle.N
    G = oracle.empty()
    G.compose(oracle.build(), inplace=True)
    append_diffuser(G, range(n))
    cG = G.to_gate(label="G").control(1)
    count = QuantumRegister(t, "count")
    work = QuantumRegister(oracle.num_qubits, "work")
    creg = ClassicalRegister(t, "c")
    qc = QuantumCircuit(count, work, creg)
    qc.h(count)
    qc.h(work[:n])
    for i in range(t):
        for _ in range(2 ** i):
            qc.append(cG, [count[i], *work])
    from qiskit.circuit.library import QFTGate
    qc.append(QFTGate(t).inverse(), count)
    qc.measure(count, creg)
    sim = get_simulator(qc.num_qubits, seed)
    t0 = time.perf_counter()
    counts = sim.run(transpile(qc, sim, optimization_level=1, seed_transpiler=seed or 0),
                     shots=shots).result().get_counts()
    secs = time.perf_counter() - t0
    est = {}
    for bits, c in counts.items():
        phi = int(bits, 2) / 2 ** t
        m_hat = N * math.sin(math.pi * phi) ** 2
        est[round(m_hat, 3)] = est.get(round(m_hat, 3), 0) + c
    best = max(est.items(), key=lambda kv: kv[1])[0]
    return {"estimate": best, "rounded": int(round(best)), "distribution": est,
            "controlled_grover_calls": 2 ** t - 1, "qubits": qc.num_qubits, "seconds": secs}
