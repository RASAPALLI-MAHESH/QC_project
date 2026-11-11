"""Q-FraudScan result interface (blueprint §14 phase 9).

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from qfraudscan.pipeline import run_experiment
from qfraudscan.visualization.performance_plot import plot_cost_breakdown
from qfraudscan.visualization.probability_plot import plot_measurement_histogram, plot_success_vs_iterations

st.set_page_config(page_title="Q-FraudScan", layout="wide")
st.title("Q-FraudScan")
st.caption("Multi-target Grover search for suspicious financial transactions, simulated with Qiskit Aer. "
           "Query counts are idealised oracle complexity, not a hardware speedup claim.")

STAGES = {
    "Stage 1: explicit index oracle": "index",
    "Stage 2: QROM + fraud rule": "rule",
    "Stage 3: compiled decision tree": "tree",
}

with st.sidebar:
    st.header("Experiment")
    stage = STAGES[st.radio("Oracle", list(STAGES), index=1)]
    n_index = st.slider("Index qubits (N = 2^n)", 3, 6 if stage != "index" else 7, 4)
    seed = st.number_input("Seed", 0, 10_000, 42)
    cfg = {"name": f"app_{stage}", "seed": int(seed),
           "data": {"source": "synthetic", "pool_size": 20000, "fraud_rate": 0.05},
           "search_set": {"n_index": n_index},
           "search": {"trials": 10, "find_all_trials": 2, "shots": 2048}}
    if stage == "index":
        N = 2 ** n_index
        marked = st.multiselect("Marked transactions", [f"T{i + 1}" for i in range(N)],
                                default=[f"T{i + 1}" for i in (2, 4, 6) if i < N])
        cfg["oracle"] = {"type": "index", "marked": [int(m[1:]) - 1 for m in marked]}
        cfg["search_set"]["fraud_fraction"] = None
    else:
        cfg["search_set"]["fraud_fraction"] = st.slider("Label fraud share in the sample", 0.0, 0.5, 0.25, 0.05)
    if stage == "rule":
        amount = st.number_input("amount >", 1000, 500_000, 50_000, step=5000)
        freq = st.slider("frequency >", 0, 6, 5)
        cfg["features"] = {"amount": {"bits": 4, "kind": "continuous"},
                           "frequency": {"bits": 3, "kind": "integer"}}
        cfg["oracle"] = {"type": "rule", "conditions": [["amount", ">", amount], ["frequency", ">", freq]]}
    if stage == "tree":
        depth = st.slider("Tree depth", 1, 3, 2)
        cfg["oracle"] = {"type": "tree", "tree": {"max_depth": depth, "min_samples_leaf": 20}}
    cfg["ml_baselines"] = stage != "index" and st.checkbox("Classical ML baselines", value=False)
    go = st.button("Run quantum search", type="primary")


@st.cache_data(show_spinner=False)
def _run(cfg_json: str) -> dict:
    return run_experiment(json.loads(cfg_json), out_dir=None)


if not go and "result" not in st.session_state:
    st.info("Choose an oracle in the sidebar and press **Run quantum search**.")
    st.stop()
if go:
    with st.spinner("Building the oracle and simulating Grover search..."):
        try:
            st.session_state["result"] = _run(json.dumps(cfg, sort_keys=True))
        except Exception as e:  # surface config errors in the UI
            st.error(f"{type(e).__name__}: {e}")
            st.stop()

r = st.session_state["result"]
ver = r["verification"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions N", r["N"])
c2.metric("Suspicious M (predicate)", r["M"])
c3.metric("Found by quantum search", len(r["find_all"]["found"]))
c4.metric("Oracle verified", "PASS" if ver.get("matches") else ("FAIL" if ver.get("checked") else "skipped"))

if r["oracle"]["spec_rule"]:
    st.markdown(f"**Rule:** `{r['oracle']['spec_rule']}` → compiled `{r['oracle']['compiled_rule']}`")
elif r["oracle"]["compiled_rule"]:
    st.markdown(f"**Compiled tree:** `{r['oracle']['compiled_rule']}`")

for line in r["comparison"]["verdict"]:
    st.markdown(f"- {line}")

tab_res, tab_cmp, tab_plots, tab_cost = st.tabs(["Candidates", "Classical vs quantum", "Probabilities", "Circuit cost"])

with tab_res:
    cols = [c for c in ["transaction", "binary_index", "type", "amount", "frequency", "drain_ratio",
                        "predicate", "quantum_found", "found_order", "isFraud"] if c in r["_candidates"]]
    st.dataframe(r["_candidates"][cols], hide_index=True)

with tab_cmp:
    cmp, stt = r["comparison"], r["statistics"]
    st.table(pd.DataFrame({
        "Classical": [f"{cmp['first_hit']['classical_expected_queries']:.1f}", cmp["find_all"]["classical_queries"],
                      f"{cmp['runtime_s']['classical_scan']:.4f}"],
        "Quantum": [f"{cmp['first_hit']['quantum_total_queries_mean']:.1f} ({stt['bbht_success_rate']:.0%} success)",
                    cmp["find_all"]["quantum_total_queries"],
                    f"{cmp['runtime_s']['oracle_build'] + cmp['runtime_s']['quantum_simulation']:.2f}"],
    }, index=["Queries to first hit", "Queries to find all", "Wall clock (s, simulated)"]).astype(str))
    det = r["detection"]
    rows = {"Quantum findings": det["quantum_findings_vs_labels"], "Predicate": det["predicate_vs_labels"]}
    rows.update({f"ML: {k}": v for k, v in det.get("ml_baselines_pool", {}).items()})
    st.markdown("**Detection quality against dataset labels**")
    st.dataframe(pd.DataFrame(rows).T[["precision", "recall", "f1", "fpr"]].round(3))

with tab_plots:
    marked = r["_candidates"].index[r["_candidates"]["predicate"] == 1].tolist()
    a, b = st.columns(2)
    with a:
        fig = plot_measurement_histogram(r["known_M_analysis"]["counts"], r["N"], marked,
                                         k=r["known_M_analysis"]["k_opt"])
        st.pyplot(fig)
        plt.close(fig)
    with b:
        fig = plot_success_vs_iterations(r["_P"], marked, r["N"])
        st.pyplot(fig)
        plt.close(fig)

with tab_cost:
    cost = r["cost"]
    st.markdown(f"{cost['qubits']} qubits ({cost['index_qubits']} index + {cost['ancillas']} ancilla). "
                f"Oracle: {cost['oracle']['cx']} CX, depth {cost['oracle']['depth']}.")
    fig = plot_cost_breakdown(cost)
    st.pyplot(fig)
    plt.close(fig)
