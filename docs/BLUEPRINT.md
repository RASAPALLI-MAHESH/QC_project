# Q-FraudScan
## Technical Architecture & Implementation Blueprint

**Project Title:** Q-FraudScan: Multi-Target Quantum Search for Suspicious Financial Transaction Identification

**Project Type:** Hybrid Classical–Quantum Computing Application

**Primary Objective:** Implement and experimentally evaluate a quantum-search-based approach for identifying suspicious financial transactions using multi-target Grover's algorithm.

**Development Environment:** Python, Qiskit, Qiskit Aer Simulator

**Implementation Level:** Beginner to Advanced

**Document Purpose:** Technical reference, architecture specification, implementation roadmap and future development guide.

---

# 1. Project Overview

Q-FraudScan is a hybrid classical–quantum financial fraud identification system.

The project explores how quantum search algorithms can identify suspicious financial transactions from a large collection of transaction records.

The central algorithm is Grover's quantum search algorithm, extended to support multiple marked states.

Unlike a conventional classical fraud-detection pipeline that evaluates every transaction sequentially, the proposed quantum architecture uses a reversible quantum oracle to evaluate a fraud predicate on transaction indices represented in quantum superposition.

The objective is to investigate whether quantum amplitude amplification can reduce the number of fraud-predicate evaluations compared with classical unstructured search.

**Important research distinction:** A reduction in quantum oracle queries does not automatically establish faster real-world execution. Data encoding, reversible computation, circuit depth, simulation cost and measurement must also be considered.

# 2. Problem Statement

Financial institutions process large volumes of transactions. Identifying suspicious activity efficiently is an important challenge.

Traditional approaches include:

- Rule-based fraud detection.
- Logistic regression.
- Random Forest.
- Decision Trees.
- XGBoost.
- Neural-network-based classification.

These approaches evaluate transaction characteristics and assign fraud predictions or risk scores.

Q-FraudScan investigates a different computational question:

Can quantum search identify transaction indices satisfying a defined fraud predicate with fewer predicate queries than classical unstructured search?

The project will investigate this question through quantum circuit simulation and controlled experiments.

# 3. Core Architecture

## 3.1 Hybrid Classical–Quantum Architecture

The system has six primary components.

1. Financial transaction dataset.
2. Classical fraud-rule or ML model specification.
3. Reversible fraud-decision circuit.
4. Quantum data-access mechanism.
5. Multi-target Grover search.
6. Classical result verification and reporting.

### Architecture diagram

```text
           FINANCIAL TRANSACTION DATASET
                        |
                        v
             FEATURE REPRESENTATION
                        |
                        v
          CLASSICAL FRAUD FUNCTION
           (Reference specification)
                        |
                        v
           REVERSIBLE CIRCUIT DESIGN
                        |
             +----------+----------+
             |                     |
             v                     v
       TRANSACTION INDEX       QUANTUM DATA
          REGISTER            LOADING (QROM)
             |                     |
             +----------+----------+
                        |
                        v
              REVERSIBLE ORACLE
                        |
                        v
              PHASE MARKING
                        |
                        v
              GROVER DIFFUSION
                        |
                        v
              QUANTUM MEASUREMENT
                        |
                        v
             CANDIDATE INDICES
                        |
                        v
           CLASSICAL DATA RETRIEVAL
                        |
                        v
            INDEPENDENT VERIFICATION
                        |
                        v
              FRAUDSCAN REPORT
```

# 4. Understanding the Core Concepts

## 4.1 Financial Transaction Features

Features are measurable characteristics of financial transactions.

Example:

| Feature | Example value |
|---|---:|
| Transaction amount | ₹95,000 |
| Transaction frequency | 8 per hour |
| Previous sender balance | ₹1,20,000 |
| New sender balance | ₹25,000 |
| Account age | 3 days |
| Transaction type | TRANSFER |

These features help define the conditions under which a transaction may be considered suspicious.

Potential features:

- Transaction amount.
- Transaction frequency.
- Sender balance.
- Receiver balance.
- Transaction type.
- Account age.
- Transaction timing.
- Unusual transaction behaviour.

The initial implementation should use only a few features to keep quantum circuit complexity manageable.

## 4.2 Classical Fraud Decision Function

The fraud decision function defines what qualifies as suspicious.

Initial example:

```python
def detect_fraud(transaction):

    if (
        transaction["amount"] > 50000
        and transaction["frequency"] > 5
    ):
        return 1

    return 0
```

Mathematical representation:

\[
f(x)=
\begin{cases}
1 & amount(x)>50000 \land frequency(x)>5\\
0 & \text{otherwise}
\end{cases}
\]

This function is the reference specification for the quantum oracle.

**Important:** Do not run this function over every transaction to produce the marked-index list before quantum search. That would perform the complete classical search first.

The function can be evaluated separately on test examples to verify that the quantum circuit implements the same decision logic.

## 4.3 Quantum Oracle

The oracle is a reversible quantum circuit that marks states satisfying the fraud condition.

For a phase oracle:

\[
U_f|x\rangle=(-1)^{f(x)}|x\rangle
\]

Where:

- \(x\) is a transaction index or encoded transaction input.
- \(f(x)\) is the fraud predicate.
- A result of 1 indicates suspicious activity.
- A result of 0 indicates a normal transaction.

The oracle reverses the phase of suspicious states.

It does not directly increase their measurement probabilities.

## 4.4 Reversible Computation

Classical Python functions are not automatically quantum circuits.

The fraud decision logic must be converted into reversible operations.

A standard reversible oracle can be represented as:

\[
U_f|x\rangle|y\rangle
=
|x\rangle|y\oplus f(x)\rangle
\]

The auxiliary output qubit stores the result reversibly.

Preparing the output qubit in the state:

\[
|-\rangle=
\frac{|0\rangle-|1\rangle}{\sqrt{2}}
\]

allows the computation to implement phase marking.

Temporary feature and arithmetic registers must be uncomputed before the Grover diffusion operator acts on the search register.

## 4.5 QROM: Quantum Read-Only Memory

QROM is a quantum circuit mechanism for loading data associated with an index.

Conceptually:

\[
|x\rangle|0\rangle
\rightarrow
|x\rangle|D[x]\rangle
\]

Where D[x] represents the features of transaction x.

For example:

\[
|010\rangle|0\rangle
\rightarrow
|010\rangle|\text{T3 features}\rangle
\]

The index remains available while the feature information is loaded into auxiliary registers.

QROM must be implemented using reversible gates.

Its gate count, circuit depth, ancilla requirements and construction cost must be included in performance evaluation.

# 5. Quantum Search Mechanism

## 5.1 Transaction Index Encoding

For eight transactions:

\[
N=8
\]

Required search qubits:

\[
n=\log_2(N)=3
\]

Each transaction is represented by a three-bit index.

| Transaction | Binary index |
|---|---|
| T1 | 000 |
| T2 | 001 |
| T3 | 010 |
| T4 | 011 |
| T5 | 100 |
| T6 | 101 |
| T7 | 110 |
| T8 | 111 |

## 5.2 Superposition

Apply Hadamard gates to the three search qubits:

\[
H^{\otimes 3}|000\rangle
\]

The resulting state is:

\[
|\psi\rangle=
\frac{1}{\sqrt{8}}
\sum_{x=0}^{7}|x\rangle
\]

All eight transaction indices are represented in an equal superposition.

## 5.3 Oracle Phase Marking

Assume T3, T5 and T7 satisfy the fraud predicate.

Their corresponding indices are:

- 010
- 100
- 110

The oracle changes their amplitudes from positive to negative.

\[
U_f|x\rangle=(-1)^{f(x)}|x\rangle
\]

The probability magnitudes remain unchanged immediately after oracle application.

## 5.4 Diffusion Operator

The diffusion operator performs amplitude amplification.

\[
D=2|\psi\rangle\langle\psi|-I
\]

After applying the oracle and diffusion operator repeatedly, the probability of measuring a marked state increases.

## 5.5 Measurement

The quantum circuit measures the search register.

Possible outcomes include:

- 010 → T3
- 100 → T5
- 110 → T7

The output represents candidate transaction indices, not a complete financial fraud report.

# 6. Critical Architectural Decision

## Do not perform classical full-dataset fraud detection before quantum search.

Incorrect approach:

```text
All transactions
      |
      v
Classical fraud detection
      |
      v
List of suspicious transactions
      |
      v
Quantum search
```

This architecture has already performed the search classically.

The quantum component would have no meaningful search advantage.

## Correct approach

```text
All transaction records
      |
      v
Define fraud decision logic
      |
      v
Compile logic into reversible gates
      |
      v
Quantum oracle evaluates predicate
      |
      v
Grover amplitude amplification
      |
      v
Measure candidate indices
      |
      v
Classical verification
```

The classical fraud function serves as the specification and validation reference.

The quantum circuit evaluates the same logical condition coherently over the quantum search space.

# 7. Proposed Implementation Strategy

Development will proceed through progressively more sophisticated implementations.

## Stage 1: Direct Reversible Index Predicate

Start with 8–16 manually constructed transactions.

Use a simple predicate based on transaction-index bits or a fixed, explicitly defined index-to-feature mapping.

Objectives:

- Understand quantum gates.
- Build a phase oracle.
- Implement Grover's algorithm.
- Verify multiple marked states.
- Measure success probabilities.

This stage is a controlled quantum-search prototype, not yet a complete financial-data oracle.

## Stage 2: QROM and Reversible Fraud Rules

Implement:

- Transaction index registers.
- Feature registers.
- QROM-style feature loading.
- Reversible comparison operations.
- Boolean AND operations.
- Phase marking.
- Uncomputation.

Example predicate:

\[
f(x)=
(amount(x)>50000)
\land
(frequency(x)>5)
\]

This is the first stage that demonstrates a transaction-feature-based quantum fraud oracle.

## Stage 3: ML Decision Tree Integration

Train a classical Decision Tree using a financial fraud dataset.

Proposed workflow:

1. Prepare transaction features.
2. Train a Decision Tree.
3. Export its threshold and branching conditions.
4. Convert its Boolean decision logic into reversible gates.
5. Construct a phase oracle.
6. Use the oracle in Grover's algorithm.
7. Compare the quantum implementation with the original classical model.

Start with a shallow tree to control circuit complexity.

Random Forest and XGBoost integration can be explored later.

# 8. Dataset Strategy

Recommended initial dataset: PaySim synthetic financial transaction dataset.

Potential columns:

| Column | Meaning |
|---|---|
| step | Time step |
| type | Transaction type |
| amount | Transaction amount |
| oldbalanceOrg | Previous sender balance |
| newbalanceOrig | New sender balance |
| oldbalanceDest | Previous receiver balance |
| newbalanceDest | New receiver balance |
| isFraud | Fraud label |

The `isFraud` column is the dataset's reference label.

It must not be used to construct the quantum oracle's marked-state list in the main experiment.

Use it for independent evaluation and validation.

Recommended preprocessing:

- Remove irrelevant columns.
- Handle missing values.
- Encode categorical features.
- Normalize or quantize numerical values.
- Select a manageable subset.
- Keep the original fraud labels for evaluation only.

# 9. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11+ | Main development language |
| Qiskit | Quantum circuit construction |
| Qiskit Aer | Local quantum simulation |
| NumPy | Numerical calculations |
| Pandas | Transaction processing |
| Scikit-learn | Classical ML |
| Matplotlib | Graphs and visualizations |
| Jupyter | Experiments and analysis |
| Streamlit | Optional user interface |

Initial execution environment: Local Qiskit simulator.

Real quantum hardware is outside the initial implementation scope.

# 10. Proposed Project Structure

```text
Q-FraudScan/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_classical_fraud_detection.ipynb
│   └── 03_quantum_experiments.ipynb
│
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   └── preprocessing.py
│   │
│   ├── classical/
│   │   ├── fraud_rules.py
│   │   ├── decision_tree.py
│   │   └── evaluation.py
│   │
│   ├── quantum/
│   │   ├── registers.py
│   │   ├── qrom.py
│   │   ├── reversible_logic.py
│   │   ├── oracle.py
│   │   ├── diffuser.py
│   │   ├── grover.py
│   │   └── simulator.py
│   │
│   ├── evaluation/
│   │   ├── classical_benchmark.py
│   │   ├── quantum_benchmark.py
│   │   └── comparison.py
│   │
│   ├── visualization/
│   │   ├── probability_plot.py
│   │   └── performance_plot.py
│   │
│   └── main.py
│
├── tests/
│   ├── test_fraud_rules.py
│   ├── test_qrom.py
│   ├── test_oracle.py
│   └── test_grover.py
│
├── results/
│
├── requirements.txt
├── README.md
└── .gitignore
```

# 11. Performance Evaluation Strategy

The project must compare classical and quantum search under equivalent conditions.

## 11.1 Classical Baseline

Implement classical unstructured search using the same fraud predicate.

Measure:

- Number of predicate evaluations.
- Execution time.
- Number of transactions examined.
- Number of suspicious transactions found.

Also maintain a separate classical ML baseline to assess fraud-classification quality.

## 11.2 Quantum Benchmark

Measure:

- Number of search qubits.
- Number of oracle calls.
- Number of Grover iterations.
- Success probability.
- Total circuit gates.
- Circuit depth.
- Ancilla qubits.
- Data-loading cost.
- Simulator execution time.

## 11.3 Search Complexity

For N items and M marked targets:

Classical randomized search for one target:

\[
O(N/M)
\]

Ideal Grover search:

\[
O(\sqrt{N/M})
\]

Approximate optimal Grover iteration count:

\[
k\approx
\frac{\pi}{4}\sqrt{\frac{N}{M}}-\frac12
\]

These are idealized oracle-query complexities.

If all M targets must be enumerated, repeated quantum searches are necessary. The overall query complexity becomes approximately:

\[
O(\sqrt{NM})
\]

under the standard known-target-count setting.

## 11.4 Experimental Dataset Sizes

Start with:

| Dataset size | Search qubits |
|---:|---:|
| 8 | 3 |
| 16 | 4 |
| 32 | 5 |
| 64 | 6 |
| 128 | 7 |

Vary the number of marked targets at each size.

## 11.5 Required Evaluation Metrics

**Search metrics:**

- Oracle query complexity.
- Grover iterations.
- Success probability.
- Number of candidates retrieved.

**Circuit metrics:**

- Qubit count.
- Gate count.
- Circuit depth.
- Ancilla count.

**Fraud-detection metrics:**

- Precision.
- Recall.
- F1-score.
- False positive rate.

**Runtime metrics:**

- Classical predicate evaluation time.
- Quantum circuit construction time.
- Quantum simulation time.
- Data-loading overhead.

Do not claim practical quantum speedup based solely on fewer Grover iterations.

# 12. Expected Limitations

1. Qiskit simulation is classical simulation of quantum circuits, not actual quantum hardware execution.
2. Loading classical transaction data into quantum states can be expensive.
3. Reversible arithmetic and comparison operations require additional gates and ancilla qubits.
4. ML model compilation into reversible gates can create large circuits.
5. Grover search requires a suitable oracle.
6. Grover's advantage concerns query complexity, not necessarily complete application runtime.
7. Measuring a quantum state produces probabilistic results.
8. Finding every suspicious transaction requires additional searches or enumeration procedures.
9. Current quantum hardware has significant noise and circuit-depth constraints.

These limitations must be discussed in the final research evaluation.

# 13. Development Milestones

| Milestone | Deliverable | Status | Where |
|---|---|---|---|
| 1 | Python and Qiskit environment | Done | `pyproject.toml`, `requirements.txt` (Qiskit 2.6, Aer 0.17) |
| 2 | First quantum circuits | Done | Stage 1 `IndexListOracle`, `qfraudscan demo` |
| 3 | Transaction feature representation | Done | `data/` (synthetic + PaySim loader, derived features, exact quantizer) |
| 4 | Classical fraud predicate | Done | `classical/fraud_rules.py` (DNF `Rule`, `detect_fraud`) |
| 5 | Reversible Boolean oracle | Done | `quantum/reversible_logic.py`, `quantum/oracle.py` |
| 6 | QROM implementation | Done | `quantum/qrom.py` |
| 7 | Multi-target Grover implementation | Done | `quantum/grover.py` (fixed k, BBHT, find-all, quantum counting) |
| 8 | Quantum simulator integration | Done | `quantum/simulator.py`, `quantum/verification.py` |
| 9 | Decision Tree integration | Done | `classical/decision_tree.py`, `configs/stage3_tree.yaml` |
| 10 | Classical vs quantum benchmarking | Done | `evaluation/`, `qfraudscan sweep` |
| 11 | Visualization and reporting | Done | `visualization/`, `report.md`, `app/streamlit_app.py` |
| 12 | Final project documentation | Done | `README.md`, `notebooks/`, this document |

Status as of 2026-11-11. Real-hardware execution and Random Forest/XGBoost compilation remain out of scope (§9, §7).

# 14. Recommended Development Order

Follow this order strictly.

**Phase 1 — Quantum fundamentals**

Understand qubits, superposition, Hadamard gates, controlled gates, measurement and quantum circuits.

**Phase 2 — Classical transaction processing**

Prepare a small dataset and implement a reference fraud predicate.

**Phase 3 — Direct quantum oracle**

Implement a multi-target phase oracle and verify phase marking.

**Phase 4 — Reversible feature loading**

Build QROM and feature registers.

**Phase 5 — Feature-based quantum oracle**

Implement the fraud condition using reversible arithmetic and comparison gates.

**Phase 6 — Grover integration**

Combine state preparation, oracle, diffusion and measurement.

**Phase 7 — ML integration**

Train and compile a small Decision Tree.

**Phase 8 — Benchmarking**

Compare classical and quantum query complexity, circuit complexity and actual runtime.

**Phase 9 — Final application**

Build the Q-FraudScan result interface and generate experimental reports.

# 15. Definition of Project Success

Q-FraudScan will be considered successfully implemented when:

- The transaction dataset can be loaded and processed.
- The classical fraud predicate works correctly.
- The reversible oracle implements the same predicate.
- Oracle correctness is verified against independent classical test cases.
- Multiple suspicious states can be marked.
- Grover amplification increases the probability of measuring marked states.
- Results can be retrieved and independently validated.
- Experiments can be repeated with different dataset sizes and fraud densities.
- Classical and quantum performance measurements are reported transparently.
- Circuit complexity and data-loading overhead are included in the final analysis.

# 16. Final Research Direction

The primary research objective is not to claim that quantum computers are already faster than classical fraud detection.

The objective is to implement a genuine multi-target quantum search architecture and experimentally investigate its advantages, limitations and computational costs.

The most important design principle is:

**Classical computing defines and validates the fraud decision logic. Quantum computing performs the search through reversible oracle evaluation and amplitude amplification.**

The classical fraud function must not precompute the complete suspicious transaction list before the main quantum-search experiment.

The final project should establish whether the theoretical quadratic query advantage remains meaningful when real oracle construction and data-access costs are included.

---

**Project Name:** Q-FraudScan

**Core Algorithm:** Multi-Target Grover Search

**Core Architecture:** Hybrid Classical–Quantum

**Initial Execution Platform:** Qiskit Aer Simulator

**Final Objective:** A reproducible, technically validated quantum fraud-search implementation with honest classical-versus-quantum benchmarking.
