"""Quantum-side measurements: circuit cost (per component) and search statistics."""

from __future__ import annotations

import math
import time

import numpy as np

from ..quantum.diffuser import diffuser_circuit
from ..quantum.grover import GroverSearch, optimal_iterations, theoretical_success
from ..quantum.simulator import circuit_metrics


def oracle_cost(oracle, seed: int = 7) -> dict:
    t0 = time.perf_counter()
    oc = oracle.build()
    build_s = time.perf_counter() - t0
    full = circuit_metrics(oc, seed)
    comps = {}
    for name, (circ, mult) in oracle.components().items():
        m = circuit_metrics(circ, seed)
        comps[name] = {"cx": m["cx"] * mult, "u": m["u"] * mult, "depth": m["depth"] * mult}
    diff = circuit_metrics(diffuser_circuit(oracle.n_index), seed)
    return {"oracle": full, "components": comps, "diffuser": diff, "build_s": build_s,
            "qubits": oracle.num_qubits, "index_qubits": oracle.n_index,
            "ancillas": oracle.num_qubits - oracle.n_index}


def search_statistics(engine: GroverSearch, verify, truth: np.ndarray, rng: np.random.Generator,
                      trials: int = 20, find_all_trials: int = 3, factor: float = 9.0,
                      max_find_all_M: int | None = None) -> dict:
    """BBHT first-hit statistics, find-all statistics, and the known-M (analysis-only) optimum."""
    N = engine.N
    marked = set(np.flatnonzero(truth).tolist())
    M = len(marked)
    budget = math.ceil(factor * math.sqrt(N))
    first = [engine.bbht(verify, rng, max_oracle_calls=budget) for _ in range(trials)]
    out = {
        "M": M,
        "bbht_success_rate": float(np.mean([r.found is not None for r in first])),
        "bbht_oracle_calls_mean": float(np.mean([r.oracle_calls for r in first])),
        "bbht_verifications_mean": float(np.mean([r.verifications for r in first])),
        "bbht_false_found": int(sum(r.found is not None and r.found not in marked for r in first)),
    }
    k = optimal_iterations(N, M)
    P = engine.iteration_probabilities(max(k, 1))
    out.update({"known_M_k_opt": k, "known_M_p_success_sim": float(P[k, list(marked)].sum()) if M else 0.0,
                "known_M_p_success_theory": theoretical_success(N, M, k)})
    if find_all_trials and (max_find_all_M is None or M <= max_find_all_M):
        fa = [engine.find_all(verify, rng, factor) for _ in range(find_all_trials)]
        out.update({
            "find_all_oracle_calls_mean": float(np.mean([r.oracle_calls for r in fa])),
            "find_all_verifications_mean": float(np.mean([r.verifications for r in fa])),
            "find_all_recall_mean": float(np.mean([len(set(r.found) & marked) / M if M else 1.0 for r in fa])),
            "find_all_example": sorted(fa[0].found),
        })
    out["simulation_s"] = engine.sim_seconds
    return out
