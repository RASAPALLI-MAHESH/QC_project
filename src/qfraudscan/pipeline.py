"""End-to-end Q-FraudScan experiment (blueprint §3 architecture, §11 evaluation).

Data flow, matching the "correct approach" of blueprint §6:

    dataset -> features -> quantize -> fraud logic (spec) -> reversible oracle
        -> multi-target Grover (BBHT / find-all) -> candidate indices
        -> classical verification of each candidate -> report

Honesty rules this module enforces:

* The oracle builder receives only the *quantized data tables* and the
  *rule*. It never receives a marked-index list computed from the predicate.
* The dataset label ``isFraud`` is used only to stratify the search sample
  (an experiment-design knob) and to score detection quality afterwards.
* Every classical predicate evaluation goes through a :class:`CountingFn`.
  Separate counters are kept for (a) the classical baseline scan, (b) the
  verifications made during quantum search, and (c) the repeated-trial
  statistics, so the counts are never mixed up.
* The classical baseline scan also gives the ground truth used to *validate*
  the oracle and to score recall. It is never fed back into the search.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .classical.decision_tree import train_tree, tree_to_rule
from .classical.evaluation import classification_metrics, ml_baselines
from .classical.fraud_rules import Condition, Rule, quantize_rule, required_edges
from .config import load_config
from .data.loader import load_dataset
from .data.preprocessing import FeatureSpec, Quantizer, add_derived_features, sample_search_set
from .evaluation.classical_benchmark import classical_scan
from .evaluation.comparison import compare
from .evaluation.quantum_benchmark import oracle_cost, search_statistics
from .quantum.grover import GroverSearch, optimal_iterations
from .quantum.oracle import FeatureRuleOracle, IndexListOracle, OracleBase
from .quantum.verification import verify_oracle

DEFAULT_RULE = [["amount", ">", 50000], ["frequency", ">", 5]]
DEFAULT_RULE_FEATURES = {
    "amount": {"bits": 4, "kind": "continuous"},
    "frequency": {"bits": 3, "kind": "integer"},
}
DEFAULT_TREE_FEATURES = {
    "amount": {"bits": 3, "kind": "continuous"},
    "drain_ratio": {"bits": 2, "kind": "continuous"},
    "is_transfer_type": {"bits": 1, "kind": "integer"},
    "frequency": {"bits": 3, "kind": "integer"},
}


class CountingFn:
    """Index -> {0,1} predicate wrapper that counts every classical evaluation."""

    def __init__(self, fn: Callable[[int], int]):
        self._fn = fn
        self.calls = 0

    def __call__(self, index: int) -> int:
        self.calls += 1
        return int(self._fn(int(index)))


@dataclass
class Prepared:
    cfg: dict
    search_set: pd.DataFrame
    oracle: OracleBase
    reference: Callable[[int], int]  # uncounted; wrap in CountingFn per use
    reference_kind: str
    spec_rule: Rule | None = None
    oracle_rule: Rule | None = None
    quantized: pd.DataFrame | None = None
    feature_bits: dict = field(default_factory=dict)
    pool: pd.DataFrame | None = None
    tree: object | None = None


# ---------------------------------------------------------------- preparation -------
def parse_rule(ocfg: dict) -> Rule:
    """Build a Rule from config: ``conditions`` (one AND-term) or ``terms`` (DNF)."""
    name = ocfg.get("name", "rule")
    if "terms" in ocfg:
        terms = tuple(tuple(Condition(f, op, float(v)) for f, op, v in term) for term in ocfg["terms"])
        return Rule(terms, exclusive=bool(ocfg.get("exclusive", False)), name=name)
    return Rule.conjunction(ocfg.get("conditions", DEFAULT_RULE), name=name)


def _specs(cfg: dict, otype: str) -> dict[str, FeatureSpec]:
    feats = cfg.get("features") or (DEFAULT_TREE_FEATURES if otype == "tree" else DEFAULT_RULE_FEATURES)
    return {name: FeatureSpec(name, int(s["bits"]), s.get("kind", "continuous")) for name, s in feats.items()}


def prepare(cfg: dict | str | Path) -> Prepared:
    cfg = load_config(cfg)
    seed = int(cfg["seed"])
    otype = cfg["oracle"].get("type", "rule")
    n = int(cfg["search_set"]["n_index"])
    pool = add_derived_features(load_dataset(cfg["data"], seed))

    if otype == "tree":
        # Hold out the search records from tree training.
        train_pool, search_pool = train_test_split(pool, test_size=0.5, random_state=seed,
                                                   stratify=pool["isFraud"])
    else:
        train_pool = search_pool = pool
    search = sample_search_set(search_pool, n, cfg["search_set"].get("fraud_fraction"), seed)

    if otype == "index":
        marked = sorted(set(int(m) for m in cfg["oracle"].get("marked", [])))
        marked_set = set(marked)
        return Prepared(cfg, search, IndexListOracle(n, marked), lambda i: int(i in marked_set),
                        "explicit index set (Stage 1 prototype)", pool=pool)

    specs = _specs(cfg, otype)
    missing = [f for f in specs if f not in pool.columns]
    if missing:
        raise ValueError(f"features {missing} are not in the dataset (columns: {list(pool.columns)})")
    bits = {name: s.bits for name, s in specs.items()}

    if otype == "rule":
        rule = parse_rule(cfg["oracle"])
        unknown = [f for f in rule.features if f not in specs]
        if unknown:
            raise ValueError(f"rule uses {unknown}, which have no entry under 'features'")
        q = Quantizer(specs).fit(train_pool, required_edges(rule))
        qrule = quantize_rule(rule, q)
        records = search[rule.features].to_dict("records")
        # Reference = the original raw-unit rule with its original operators.
        reference = lambda i: rule.evaluate(records[i])  # noqa: E731
        Xs = q.transform(search)
        tables = {f: Xs[f].to_numpy() for f in specs}
        oracle = FeatureRuleOracle(n, tables, bits, qrule)
        return Prepared(cfg, search, oracle, reference, "raw-unit rule (Stage 2)", rule, qrule,
                        Xs, bits, pool)

    if otype == "tree":
        tcfg = cfg["oracle"].get("tree", {})
        q = Quantizer(specs).fit(train_pool)
        Xtr = q.transform(train_pool)
        clf = train_tree(Xtr, train_pool["isFraud"].to_numpy(), max_depth=int(tcfg.get("max_depth", 3)),
                         seed=seed, class_weight=tcfg.get("class_weight", "balanced"),
                         min_samples_leaf=int(tcfg.get("min_samples_leaf", 5)))
        qrule = tree_to_rule(clf, list(specs), name=f"tree_d{clf.get_depth()}")
        Xs = q.transform(search)
        # Reference = sklearn's own predict, one record at a time (independent of the compiler).
        reference = lambda i: int(clf.predict(Xs.iloc[[i]])[0])  # noqa: E731
        tables = {f: Xs[f].to_numpy() for f in specs}
        oracle = FeatureRuleOracle(n, tables, bits, qrule)
        return Prepared(cfg, search, oracle, reference, "sklearn DecisionTree.predict (Stage 3)", None,
                        qrule, Xs, bits, pool, clf)

    raise ValueError(f"unknown oracle type {otype!r} (expected 'index', 'rule' or 'tree')")


# ---------------------------------------------------------------- experiment --------
def run_experiment(cfg: dict | str | Path, out_dir: str | Path | None = None, plots: bool = True,
                   verbose: bool = False) -> dict:
    """Run one experiment. ``out_dir=None`` returns the result without writing files."""
    t_start = time.perf_counter()
    prep = prepare(cfg)
    cfg = prep.cfg
    seed = int(cfg["seed"])
    scfg = cfg["search"]
    rng = np.random.default_rng(seed)
    oracle = prep.oracle
    N, n = oracle.N, oracle.n_index
    log = print if verbose else (lambda *a, **k: None)
    log(f"[{cfg['name']}] N={N} ({n} index qubits), oracle={type(oracle).__name__}, "
        f"{oracle.num_qubits} qubits")

    # 1. Classical baseline (also the ground truth for validation; never fed to the search).
    baseline_pred = CountingFn(prep.reference)
    classical = classical_scan(baseline_pred, N, rng)
    classical["predicate_calls"] = baseline_pred.calls
    truth = np.zeros(N, dtype=int)
    truth[classical["found"]] = 1
    M = int(truth.sum())
    log(f"  classical scan: {N} evaluations, M={M} suspicious")

    # 2. Oracle correctness against the independent classical reference.
    verification = verify_oracle(oracle, truth, seed=seed) if cfg.get("verify_oracle", True) \
        else {"checked": False, "reason": "disabled", "matches": None}
    log(f"  oracle verification: {verification.get('matches')}")

    # 3. Circuit cost.
    cost = oracle_cost(oracle)

    # 4. The FraudScan run: find every suspicious index with quantum search + verification.
    engine = GroverSearch(oracle, seed=seed)
    search_pred = CountingFn(prep.reference)
    factor = float(scfg.get("max_oracle_calls_factor", 9.0))
    fa = engine.find_all(search_pred, rng, factor)
    log(f"  find-all: {len(fa.found)} found with {fa.oracle_calls} oracle calls, "
        f"{fa.verifications} verifications")

    # 5. Repeated-trial statistics (separate counter).
    stats_pred = CountingFn(prep.reference)
    stats = search_statistics(engine, stats_pred, truth, rng, trials=int(scfg.get("trials", 20)),
                              find_all_trials=int(scfg.get("find_all_trials", 3)), factor=factor,
                              max_find_all_M=scfg.get("max_find_all_M"))

    # 6. Analysis-only views that use the known M.
    k_opt = optimal_iterations(N, M)
    counts = engine.sample_counts(k_opt, shots=int(scfg.get("shots", 2048)))
    P = engine.iteration_probabilities(max(2 * k_opt + 1, 3))

    # 7. Comparison and detection quality.
    comparison = compare(N, M, classical, stats, fa, cost)
    labels = prep.search_set["isFraud"].to_numpy().astype(int)
    found_mask = np.zeros(N, dtype=int)
    found_mask[fa.found] = 1
    detection = {
        "quantum_findings_vs_labels": classification_metrics(labels, found_mask),
        "predicate_vs_labels": classification_metrics(labels, truth),
        "label_fraud_count": int(labels.sum()),
        "find_all_recall_vs_predicate": len(set(fa.found) & set(np.flatnonzero(truth).tolist())) / M if M else 1.0,
        "false_findings": [int(x) for x in fa.found if not truth[x]],
    }
    if cfg.get("ml_baselines") and prep.pool is not None:
        feats = [c for c in (prep.feature_bits or DEFAULT_RULE_FEATURES) if c in prep.pool]
        detection["ml_baselines_pool"] = ml_baselines(prep.pool[feats], prep.pool["isFraud"], seed)

    candidates = prep.search_set.copy()
    candidates.insert(0, "binary_index", [format(i, f"0{n}b") for i in range(N)])
    candidates.insert(0, "transaction", [f"T{i + 1}" for i in range(N)])
    candidates["predicate"] = truth
    candidates["quantum_found"] = found_mask
    find_order = {x: r + 1 for r, x in enumerate(fa.found)}
    candidates["found_order"] = [find_order.get(i) for i in range(N)]

    result = {
        "name": cfg["name"],
        "config": cfg,
        "N": N, "n_index": n, "M": M,
        "oracle": {
            "type": type(oracle).__name__,
            "reference": prep.reference_kind,
            "spec_rule": str(prep.spec_rule) if prep.spec_rule else None,
            "compiled_rule": str(prep.oracle_rule) if prep.oracle_rule else None,
            "describe": oracle.describe() if hasattr(oracle, "describe") else
            {"marked_patterns": getattr(oracle, "marked", None), "qubits": oracle.num_qubits},
            "feature_bits": prep.feature_bits,
        },
        "verification": verification,
        "cost": cost,
        "classical": classical,
        "find_all": {"found": [int(x) for x in fa.found], "oracle_calls": fa.oracle_calls,
                     "verifications": fa.verifications, "bbht_runs": len(fa.searches),
                     "verification_predicate_calls": search_pred.calls},
        "statistics": stats,
        "known_M_analysis": {"k_opt": k_opt, "counts": {int(k): int(v) for k, v in counts.items()}},
        "comparison": comparison,
        "detection": detection,
        "seconds_total": time.perf_counter() - t_start,
    }
    result["_P"] = P
    result["_candidates"] = candidates
    if out_dir is not None:
        save_result(result, out_dir, plots=plots)
    return result


# ---------------------------------------------------------------- output ------------
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def save_result(result: dict, out_dir: str | Path, plots: bool = True) -> Path:
    from .visualization.performance_plot import plot_cost_breakdown
    from .visualization.probability_plot import plot_measurement_histogram, plot_success_vs_iterations

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(_jsonable(result), indent=2), encoding="utf-8")
    result["_candidates"].to_csv(out / "candidates.csv", index=False)
    if plots:
        marked = np.flatnonzero(result["_candidates"]["predicate"].to_numpy()).tolist()
        k = result["known_M_analysis"]["k_opt"]
        plot_measurement_histogram(result["known_M_analysis"]["counts"], result["N"], marked,
                                   out / "measurement_histogram.png", k=k)
        plot_success_vs_iterations(result["_P"], marked, result["N"], out / "success_vs_iterations.png")
        plot_cost_breakdown(result["cost"], out / "cost_breakdown.png")
    (out / "report.md").write_text(render_report(result, plots), encoding="utf-8")
    return out


def _f(v, nd=2):
    if v is None:
        return "–"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def render_report(r: dict, plots: bool = True) -> str:
    c, cmp, st, det, ver = r["cost"], r["comparison"], r["statistics"], r["detection"], r["verification"]
    fh, fa, g, rt = cmp["first_hit"], cmp["find_all"], cmp["gates"], cmp["runtime_s"]
    o = r["oracle"]
    lines = [
        f"# Q-FraudScan report: {r['name']}",
        "",
        f"- Search space: **N = {r['N']}** transactions ({r['n_index']} index qubits)",
        f"- Suspicious under the predicate: **M = {r['M']}** "
        f"(dataset labels mark {det['label_fraud_count']} as fraud)",
        f"- Oracle: `{o['type']}`; reference predicate: {o['reference']}",
    ]
    if o["spec_rule"]:
        lines.append(f"- Fraud rule (raw units): `{o['spec_rule']}`")
    if o["compiled_rule"]:
        lines.append(f"- Compiled rule (quantized bins): `{o['compiled_rule']}`")
    lines += [
        "",
        "## Oracle correctness",
        "",
        (f"Exact statevector check against the classical reference: **{'PASS' if ver['matches'] else 'FAIL'}** "
         f"(max amplitude error {ver['max_error']:.1e}, ancilla leakage {ver['ancilla_leak']:.1e})."
         if ver.get("checked") else f"Not checked: {ver.get('reason')}."),
        "",
        "## Search results",
        "",
        f"Find-all recovered **{len(r['find_all']['found'])} / {r['M']}** suspicious transactions "
        f"using {r['find_all']['oracle_calls']} oracle calls and {r['find_all']['verifications']} classical "
        f"verifications over {r['find_all']['bbht_runs']} BBHT runs. False findings: {len(det['false_findings'])}.",
        "",
        "| Metric | Classical | Quantum |",
        "|---|---:|---:|",
        f"| Queries to first hit | {_f(fh['classical_expected_queries'])} (expected) | "
        f"{_f(fh['quantum_total_queries_mean'])} (BBHT mean, {st['bbht_success_rate']:.0%} success) |",
        f"| Queries to find all | {fa['classical_queries']} | {fa['quantum_total_queries']} |",
        f"| Ideal Grover iterations (known M) | – | {fh['ideal_grover_iterations_known_M']} "
        f"(P = {st['known_M_p_success_sim']:.3f}, theory {st['known_M_p_success_theory']:.3f}) |",
        f"| Wall clock (s) | {rt['classical_scan']:.4f} | {rt['oracle_build'] + rt['quantum_simulation']:.2f} "
        "(build + simulation) |",
        "",
        "## Circuit cost",
        "",
        f"- Qubits: {c['qubits']} ({c['index_qubits']} index + {c['ancillas']} ancilla)",
        f"- Oracle: {c['oracle']['cx']} CX, {c['oracle']['u']} single-qubit gates, depth {c['oracle']['depth']}",
        f"- Diffuser: {c['diffuser']['cx']} CX; one Grover iteration costs {g['cx_per_grover_iteration']} CX",
        f"- QROM data loading: {g['qrom_cx']} CX ({g['data_loading_share_of_oracle']:.0%} of the oracle)",
        f"- Find-all total: about {g['find_all_total_cx']:,} CX gates",
        "",
        "## Detection quality (against dataset labels)",
        "",
        "| Predictor | Precision | Recall | F1 | FPR |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, key in [("Quantum findings", "quantum_findings_vs_labels"), ("Predicate (all N)", "predicate_vs_labels")]:
        m = det[key]
        lines.append(f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['fpr']:.3f} |")
    for name, m in det.get("ml_baselines_pool", {}).items():
        lines.append(f"| ML baseline (pool): {name} | {m['precision']:.3f} | {m['recall']:.3f} | "
                     f"{m['f1']:.3f} | {m['fpr']:.3f} |")
    lines += ["", "## Findings", ""] + [f"- {v}" for v in cmp["verdict"]]
    if plots:
        lines += ["", "## Figures", "",
                  "![Measurement histogram](measurement_histogram.png)", "",
                  "![Success vs iterations](success_vs_iterations.png)", "",
                  "![Cost breakdown](cost_breakdown.png)"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- sweep -------------
def run_sweep(cfg: dict | str | Path, out_dir: str | Path | None = None, verbose: bool = False) -> pd.DataFrame:
    """Blueprint §11.4: vary N and the fraud density; one row per (n_index, fraud_fraction)."""
    cfg = load_config(cfg)
    sw = cfg.get("sweep") or {}
    n_values = sw.get("n_index", [3, 4, 5, 6, 7])
    fracs = sw.get("fraud_fraction", [0.1, 0.25])
    rows = []
    for n, frac in itertools.product(n_values, fracs):
        sub = copy.deepcopy(cfg)
        sub["search_set"]["n_index"] = int(n)
        sub["search_set"]["fraud_fraction"] = frac
        sub["name"] = f"{cfg['name']}_n{n}_f{frac}"
        sub["ml_baselines"] = False
        t0 = time.perf_counter()
        r = run_experiment(sub, out_dir=None, plots=False)
        cmp, st = r["comparison"], r["statistics"]
        rows.append({
            "n_index": n, "N": r["N"], "label_fraud_fraction": frac, "M": r["M"],
            "qubits": r["cost"]["qubits"], "ancillas": r["cost"]["ancillas"],
            "oracle_verified": r["verification"].get("matches"),
            "classical_first_expected": cmp["first_hit"]["classical_expected_queries"],
            "classical_first_observed": cmp["first_hit"]["classical_observed_queries"],
            "quantum_first_oracle_mean": st["bbht_oracle_calls_mean"],
            "quantum_first_total_mean": cmp["first_hit"]["quantum_total_queries_mean"],
            "bbht_success_rate": st["bbht_success_rate"],
            "classical_all": cmp["find_all"]["classical_queries"],
            "quantum_all_oracle": cmp["find_all"]["quantum_oracle_calls"],
            "quantum_all_total": cmp["find_all"]["quantum_total_queries"],
            "find_all_recall": r["detection"]["find_all_recall_vs_predicate"],
            "sqrt_N_over_M": cmp["first_hit"]["theory_sqrt_N_over_M"],
            "sqrt_NM": cmp["find_all"]["theory_sqrt_NM"],
            "k_opt": st["known_M_k_opt"], "p_success_k_opt": st["known_M_p_success_sim"],
            "oracle_cx": r["cost"]["oracle"]["cx"], "oracle_depth": r["cost"]["oracle"]["depth"],
            "qrom_cx": cmp["gates"]["qrom_cx"], "cx_per_iteration": cmp["gates"]["cx_per_grover_iteration"],
            "find_all_total_cx": cmp["gates"]["find_all_total_cx"],
            "classical_scan_s": cmp["runtime_s"]["classical_scan"],
            "quantum_sim_s": cmp["runtime_s"]["quantum_simulation"],
            "wall_s": time.perf_counter() - t0,
        })
        if verbose:
            row = rows[-1]
            print(f"  N={row['N']:4d} frac={frac:<5} M={row['M']:3d} qubits={row['qubits']:2d} "
                  f"verified={row['oracle_verified']} first: C={row['classical_first_expected']:.1f} "
                  f"Q={row['quantum_first_total_mean']:.1f} | all: C={row['classical_all']} "
                  f"Q={row['quantum_all_total']} recall={row['find_all_recall']:.2f} ({row['wall_s']:.1f}s)")
    df = pd.DataFrame(rows)
    if out_dir is not None:
        from .visualization.performance_plot import plot_gate_scaling, plot_query_scaling
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "sweep.csv", index=False)
        if (df["M"] > 0).any():
            plot_query_scaling(df, out / "query_scaling_first_hit.png", "first_hit")
            plot_query_scaling(df, out / "query_scaling_find_all.png", "find_all")
        plot_gate_scaling(df, out / "gate_scaling.png")
        (out / "sweep_report.md").write_text(render_sweep_report(cfg["name"], df), encoding="utf-8")
    return df


def render_sweep_report(name: str, df: pd.DataFrame) -> str:
    cols = ["N", "label_fraud_fraction", "M", "qubits", "oracle_verified", "classical_first_expected",
            "quantum_first_total_mean", "classical_all", "quantum_all_total", "find_all_recall",
            "cx_per_iteration", "qrom_cx"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, row in df[cols].iterrows():
        body += "| " + " | ".join(_f(v) if isinstance(v, float) else str(v) for v in row) + " |\n"
    return (f"# Q-FraudScan sweep: {name}\n\nQueries count oracle calls plus classical verifications on the "
            "quantum side and predicate evaluations on the classical side. CX counts include QROM data "
            "loading.\n\n" + head + body +
            "\n![First-hit scaling](query_scaling_first_hit.png)\n\n"
            "![Find-all scaling](query_scaling_find_all.png)\n\n![Gate scaling](gate_scaling.png)\n")
