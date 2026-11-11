"""Classical-versus-quantum comparison under equivalent conditions (blueprint §11).

Three views are reported side by side, so no single favourable number
stands alone:

1. **Query view**: predicate evaluations (classical) against oracle calls
   plus classical verifications (quantum). This is where Grover's quadratic
   advantage lives.
2. **Gate view**: each oracle call costs the whole oracle circuit, data
   loading included. Total two-qubit gates = oracle calls x (oracle CX +
   diffuser CX).
3. **Wall-clock view**: classical scan time against circuit build plus
   simulation time. This is simulation on a classical computer, so it says
   nothing about hardware runtime and is reported only for transparency.
"""

from __future__ import annotations

import math

from .classical_benchmark import expected_queries_first_hit


def compare(N: int, M: int, classical: dict, stats: dict, find_all, cost: dict) -> dict:
    """Assemble the comparison from the classical scan, BBHT statistics, one find-all run and oracle cost.

    ``find_all`` is a :class:`~qfraudscan.quantum.grover.FindAllResult`.
    """
    oracle_cx = cost["oracle"]["cx"]
    diff_cx = cost["diffuser"]["cx"]
    cx_per_iter = oracle_cx + diff_cx
    qrom_cx = cost["components"].get("qrom", {}).get("cx", 0)
    # Components are transpiled separately, so take the share of their sum, not of the whole oracle.
    comp_cx = sum(c["cx"] for c in cost["components"].values())

    q_first = stats["bbht_oracle_calls_mean"] + stats["bbht_verifications_mean"]
    c_first_expected = expected_queries_first_hit(N, M)
    q_all = find_all.oracle_calls + find_all.verifications
    c_all = N

    out = {
        "N": N,
        "M": M,
        "first_hit": {
            "classical_expected_queries": c_first_expected,
            "classical_observed_queries": classical["queries_to_first"],
            "quantum_oracle_calls_mean": stats["bbht_oracle_calls_mean"],
            "quantum_verifications_mean": stats["bbht_verifications_mean"],
            "quantum_total_queries_mean": q_first,
            "ideal_grover_iterations_known_M": stats["known_M_k_opt"],
            "theory_sqrt_N_over_M": math.sqrt(N / M) if M else None,
            "query_ratio_classical_over_quantum": c_first_expected / q_first if q_first else None,
        },
        "find_all": {
            "classical_queries": c_all,
            "quantum_oracle_calls": find_all.oracle_calls,
            "quantum_verifications": find_all.verifications,
            "quantum_total_queries": q_all,
            "theory_sqrt_NM": math.sqrt(N * M) if M else math.sqrt(N),
            "query_ratio_classical_over_quantum": c_all / q_all if q_all else None,
        },
        "gates": {
            "oracle_cx": oracle_cx,
            "diffuser_cx": diff_cx,
            "cx_per_grover_iteration": cx_per_iter,
            "qrom_cx": qrom_cx,
            "data_loading_share_of_oracle": qrom_cx / comp_cx if comp_cx else 0.0,
            "find_all_total_cx": find_all.oracle_calls * cx_per_iter,
            "first_hit_total_cx_mean": stats["bbht_oracle_calls_mean"] * cx_per_iter,
        },
        "runtime_s": {
            "classical_scan": classical["seconds"],
            "oracle_build": cost["build_s"],
            "quantum_simulation": stats["simulation_s"],
            "find_all_simulation": find_all.sim_seconds,
        },
    }
    out["verdict"] = verdict(out)
    return out


def verdict(cmp: dict) -> list[str]:
    """Plain-language findings. They never claim a practical speedup (blueprint §11.5)."""
    lines = []
    fh, fa, g = cmp["first_hit"], cmp["find_all"], cmp["gates"]
    if cmp["M"] == 0:
        lines.append("No record satisfies the predicate. Quantum search exhausted its budget, as expected.")
    r = fh["query_ratio_classical_over_quantum"]
    if r is not None and cmp["M"]:
        word = "fewer" if r > 1 else "more"
        lines.append(f"First hit: quantum used {fh['quantum_total_queries_mean']:.1f} queries vs "
                     f"{fh['classical_expected_queries']:.1f} expected classically ({word} queries, "
                     f"ratio {r:.2f}x).")
    r = fa["query_ratio_classical_over_quantum"]
    if r is not None:
        word = "fewer" if r > 1 else "more"
        lines.append(f"Find all: quantum used {fa['quantum_total_queries']} queries vs {fa['classical_queries']} "
                     f"classically ({word}, ratio {r:.2f}x).")
    if g["qrom_cx"]:
        lines.append(f"Each Grover iteration costs {g['cx_per_grover_iteration']} CX gates; "
                     f"{g['data_loading_share_of_oracle']:.0%} of the oracle is QROM data loading, "
                     "and loading grows linearly in N.")
    else:
        lines.append(f"Each Grover iteration costs {g['cx_per_grover_iteration']} CX gates. This oracle reads "
                     "no transaction data (Stage 1 prototype), so it has no data-loading cost.")
    if cmp["M"] and fa["query_ratio_classical_over_quantum"] is not None \
            and fa["query_ratio_classical_over_quantum"] < 1:
        lines.append("Find-all must also certify that no target remains (a BBHT run that exhausts its "
                     "~9·√N budget). At small N that certificate costs more than scanning every record.")
    lines.append("Query counts are idealised oracle complexity; simulated runtime is classical simulation "
                 "and is not evidence of a hardware speedup.")
    return lines
