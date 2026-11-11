import math

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qfraudscan.quantum.diffuser import diffuser_circuit
from qfraudscan.quantum.grover import (GroverSearch, optimal_iterations, quantum_count,
                                       theoretical_success)
from qfraudscan.quantum.oracle import IndexListOracle


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_diffuser_is_exactly_2ss_minus_I(n):
    N = 2 ** n
    s = np.full(N, 1 / math.sqrt(N))
    expected = 2 * np.outer(s, s) - np.eye(N)
    assert np.allclose(Operator(diffuser_circuit(n)).data, expected, atol=1e-10)


@pytest.mark.parametrize("n,M", [(3, 1), (3, 3), (4, 1), (4, 5), (5, 2), (6, 1), (7, 3)])
def test_success_probability_matches_theory(n, M):
    N = 2 ** n
    marked = np.random.default_rng(n * 10 + M).choice(N, size=M, replace=False)
    g = GroverSearch(IndexListOracle(n, marked), seed=1)
    P = g.iteration_probabilities(optimal_iterations(N, M) + 2)
    for k in range(P.shape[0]):
        assert abs(P[k, marked].sum() - theoretical_success(N, M, k)) < 1e-9


def test_blueprint_example_t3_t5_t7():
    g = GroverSearch(IndexListOracle(3, [2, 4, 6]), seed=3)
    k = optimal_iterations(8, 3)
    assert k == 1
    p = g.iteration_probabilities(k)[k]
    # sin^2(3θ) with sin^2θ = 3/8 -> exactly 27/32; the textbook example tops out at 84.4%.
    assert abs(p[[2, 4, 6]].sum() - 27 / 32) < 1e-9
    counts = g.sample_counts(k, shots=4000)
    assert abs(sum(counts.get(x, 0) for x in (2, 4, 6)) / 4000 - 27 / 32) < 0.03


@pytest.mark.parametrize("M", [1, 3, 8, 12, 16])
def test_bbht_finds_verified_target_any_density(M):
    n, N = 4, 16
    marked = set(range(M))
    g = GroverSearch(IndexListOracle(n, marked), seed=2)
    rng = np.random.default_rng(M)
    hits = 0
    for _ in range(30):
        r = g.bbht(lambda x: x in marked, rng)
        if r.found is not None:
            assert r.found in marked
            hits += 1
    assert hits >= 28


def test_find_all_recovers_all_targets():
    n, N = 5, 32
    marked = {3, 9, 17, 28}
    g = GroverSearch(IndexListOracle(n, marked), seed=4)
    rng = np.random.default_rng(0)
    recovered = [set(g.find_all(lambda x: x in marked, rng).found) == marked for _ in range(10)]
    assert sum(recovered) >= 9


def test_quantum_counting_estimates_M():
    o = IndexListOracle(4, [1, 6, 11])
    res = quantum_count(o, t=6, shots=2000, seed=5)
    assert res["rounded"] == 3
