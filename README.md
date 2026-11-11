# Q-FraudScan

Multi-target Grover search for identifying suspicious financial transactions. This is a hybrid
classical–quantum research prototype built with Qiskit and simulated with Qiskit Aer.

The project tests one question: **can quantum amplitude amplification find transactions that satisfy a fraud
predicate with fewer predicate queries than classical unstructured search, and does that advantage survive once
oracle construction and data-loading costs are counted?** It does not claim a practical speedup. Every report
places query counts beside gate counts, data-loading cost and wall-clock time.

The full design is in [docs/BLUEPRINT.md](docs/BLUEPRINT.md).

## How it works

```text
transactions -> features -> quantize -> fraud logic (rule / decision tree)  <- classical specification
                                              |
                                  compile to reversible gates
                                              |
   |idx> --H--> [ QROM load -> comparators -> phase flip -> uncompute ] -> diffuser -> ... -> measure
                                              |
                       candidate index -> classical verification -> report
```

The rules below keep the comparison honest. Each one is enforced in code and covered by tests:

- The oracle builder sees only the **quantized data tables and the rule**. The predicate is never run over the
  dataset to precompute a marked list (blueprint §6). `test_builder_never_evaluates_predicate` checks this.
- The `isFraud` label is used only to stratify the sample and to score detection quality afterwards.
- Every oracle is **verified exactly** with a statevector run against an independent classical reference.
  For a rule oracle the reference is the raw-unit rule; for a tree oracle it is sklearn's `predict`. The check
  covers the phase of all N indices and confirms that every ancilla returns to |0>.
- Classical predicate calls go through separate counters: one for the baseline scan, one for the
  verifications made during quantum search, and one for the trial statistics.
- The number of fraud targets M is unknown to the search. Search uses BBHT (Boyer–Brassard–Høyer–Tapp)
  for an unknown M. Find-all repeats BBHT and un-marks each found index inside the oracle.

## Install

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -e ".[app,dev]"
```

## Quick start

```bash
qfraudscan demo                               # blueprint §5: N=8, T3/T5/T7 -> found, P = 27/32 at k=1
qfraudscan run configs/stage2_rule.yaml       # QROM + "amount > 50000 AND frequency > 5"
qfraudscan run configs/stage3_tree.yaml       # trained decision tree compiled to an oracle
qfraudscan sweep configs/sweep.yaml           # N = 8..128 x two fraud densities (several minutes)
qfraudscan count configs/stage2_rule.yaml     # quantum counting estimate of M
streamlit run app/streamlit_app.py            # interactive result interface
pytest                                        # test suite
```

Each `run` writes `results/<name>/`, containing:

- `report.md`: findings, the classical-vs-quantum table, circuit cost and detection quality.
- `summary.json`: every number in the report.
- `candidates.csv`: each transaction with its predicate value, whether quantum search found it, the order it was found in, and its label.
- `measurement_histogram.png`, `success_vs_iterations.png` and `cost_breakdown.png`.

`sweep` writes `sweep.csv`, `sweep_report.md` and the scaling plots.

## Implementation stages

| Stage | Config | Oracle | What it shows |
|---|---|---|---|
| 1 | `stage1_index.yaml` | `IndexListOracle`: explicit index patterns | Grover mechanics and multiple marked states. It reads no data. |
| 2 | `stage2_rule.yaml` | `FeatureRuleOracle`: QROM + reversible comparators | A fraud oracle built from transaction features |
| 3 | `stage3_tree.yaml` | `FeatureRuleOracle` over a compiled `DecisionTreeClassifier` | An ML model as a quantum oracle |
| – | `paysim_rule.yaml` | Stage 2 on real PaySim data | Needs `data/raw/paysim.csv` (Kaggle `ealaxi/paysim1`) |

## Code map

| Blueprint component | Module |
|---|---|
| Dataset, features | `data/loader.py`, `data/synthetic.py`, `data/preprocessing.py` |
| Classical fraud function (spec) | `classical/fraud_rules.py`, `classical/decision_tree.py` |
| Classical ML baselines and metrics | `classical/evaluation.py` |
| QROM | `quantum/qrom.py` (Gray-code lookup table, self-inverse) |
| Reversible logic | `quantum/reversible_logic.py` (constant comparators, equality, MCZ) |
| Registers and oracle | `quantum/oracle.py` (register layout lives in `FeatureRuleOracle`) |
| Diffusion | `quantum/diffuser.py` (exactly `2|s><s| - I`, global phase included) |
| Grover, BBHT, find-all, counting | `quantum/grover.py` |
| Simulation and gate metrics | `quantum/simulator.py` |
| Oracle verification | `quantum/verification.py` |
| Benchmarks and comparison | `evaluation/classical_benchmark.py`, `evaluation/quantum_benchmark.py`, `evaluation/comparison.py` |
| Plots | `visualization/probability_plot.py`, `visualization/performance_plot.py` |
| Orchestration and CLI | `pipeline.py`, `main.py` |
| UI | `app/streamlit_app.py` |
| Notebooks | `notebooks/01_data_exploration`, `02_classical_fraud_detection`, `03_quantum_experiments` |

## Reading the results

- **Queries to first hit.** The classical figure is the expected number of random-order evaluations,
  (N+1)/(M+1). The quantum figure is the BBHT mean of oracle calls plus classical verifications. Grover's
  √(N/M) advantage appears here once N/M is large enough.
- **Queries to find all.** The classical figure is always N. The quantum find-all must also certify that no
  target remains, which means one BBHT run that exhausts its budget of about 9·√N oracle calls. At the
  simulable sizes (N ≤ 128) that certificate costs more than scanning every record, so the quantum figure is
  higher. This is a real finding, not a bug.
- **Gate view.** Every oracle call runs the whole oracle, including QROM loading, and QROM costs O(N)
  multi-controlled gates. Total CX for a search therefore grows roughly like √N·N, while a classical scan costs N.
  This is the data-access bottleneck the blueprint asks the project to quantify.
- **Wall clock** is a classical simulation of a quantum circuit. It is reported for transparency only.

### Measured (`configs/sweep.yaml`, seed 42)

Every oracle passed exact verification, and find-all recovered every predicate-true transaction at every size.

| N | M | Qubits | First hit: classical / quantum | Find all: classical / quantum | CX per iteration |
|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 14 | 8.5 / 4.7 | 16 / 64 | 3,119 |
| 32 | 1 | 15 | 16.5 / 6.8 | 32 / 86 | 8,437 |
| 64 | 2 | 16 | 21.7 / 8.0 | 64 / 114 | 22,165 |
| 128 | 5 | 17 | 21.5 / 9.2 | 128 / 204 | 54,537 |

Query counts for the first hit favour quantum search by 2–2.4× and track √(N/M). Find-all, and the gate cost
once QROM loading is included, favour the classical scan at every simulable size.

## Limitations

See blueprint §12. The main limitations are:

- Only simulation is used, and the statevector limits sizes to about 26 qubits.
- QROM loading is linear in N.
- Find-all costs more than a linear scan at small N.
- Continuous features are reduced to a few bits. The quantized rule stays exactly equivalent to the raw-unit
  rule; a test checks this row by row.
- Tree oracles grow with the number of distinct split conditions.

## Tests

```bash
pytest          # about 1 minute
```

The suite covers:

- Exhaustive comparator and equality tests.
- QROM loading on every index, with ancilla cleanup.
- Exact phase checks for every oracle type and operator.
- The diffuser against the matrix 2|s><s| − I.
- Grover success probability against sin²((2k+1)θ).
- BBHT and find-all recovery, and quantum counting.
- Quantization equivalence.
- Tree compiler equivalence against sklearn.
- End-to-end pipeline, CLI and sweep runs.
- A headless Streamlit app test.
